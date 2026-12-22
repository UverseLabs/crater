// GPU stages of the exact 3D convex hull (`gpu_convex.rs`):
//
// - `extremes_partial` / `extremes_reduce`: one extreme point per direction
//   (f32 scores; any choice is a valid input point), over every input point
//   or, with `FINE`, over the candidate list;
// - `dedupe_insert` / `dedupe_list`: exact coordinate duplicates (canonical
//   zero bits) through an open-addressing table, listing (index, first index)
//   for every later duplicate;
// - `classify`: certified f32 tests against every face of an inner polytope.
//   The coarse pass lists every input point not certified strictly inside
//   the coarse polytope as a candidate; the `FINE` pass tests the candidates
//   against the fine polytope and lists (index, direction cells) for every
//   candidate with a cell.
//
// Coordinates are read as raw u32 bits with a stride of 3 or 4 words.
struct Params {
    count: u32,
    stride: u32,
    directions: u32,
    chunk_count: u32,
    table_mask: u32,
    row: u32,
    classify_row: u32,
    // Faces `classify` tests (the inner polytope's, unpadded).
    face_count: u32,
    // Exact power-of-two axis scales applied to every point read (thin or
    // stretched inputs); ones otherwise.
    scale: vec4<f32>,
}

struct HullFace {
    plane: vec4<f32>,
    // alpha and beta (f32 bits), cells, padding
    aux: vec4<u32>,
}

// Face tiles of 256 faces for `classify_tiled`; the host pads the face list
// to whole tiles.
override FACE_TILES: u32 = 8u;
// Read points through the candidate list (and write survivors).
override FINE: bool = false;

const CHUNK: u32 = 4096u;
const NO_SLOT: u32 = 0xffffffffu;
const CANDIDATES: u32 = 3u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> coords: array<u32>;
@group(0) @binding(2) var<storage, read> directions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> extremes: array<u32>;
@group(0) @binding(5) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> first: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> slots: array<u32>;
// survivors, duplicates, table failures, candidates
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> duplicates: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read> faces: array<HullFace>;
@group(0) @binding(11) var<storage, read_write> survivors: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read_write> candidates: array<u32>;

var<workgroup> point_tile: array<vec3<f32>, 256>;
var<workgroup> face_tile: array<HullFace, 256>;

fn point_bits(index: u32) -> vec3<u32> {
    let base = index * params.stride;
    return vec3<u32>(coords[base], coords[base + 1u], coords[base + 2u]);
}

fn point_at(index: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(point_bits(index)) * params.scale.xyz;
}

// Positive and negative zero are the same coordinate.
fn canonical_bits(index: u32) -> vec3<u32> {
    let bits = point_bits(index);
    return select(bits, vec3<u32>(0u), bits == vec3<u32>(0x80000000u));
}

fn mix(value: u32) -> u32 {
    var h = value;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn linear_index(workgroup: vec3<u32>, local: u32) -> u32 {
    return (workgroup.x + workgroup.y * params.row) * 256u + local;
}

// Points of the current pass: every input point, or the candidates.
fn pass_count() -> u32 {
    if FINE {
        return atomicLoad(&counters[CANDIDATES]);
    }
    return params.count;
}

fn pass_point(slot: u32) -> u32 {
    if FINE {
        return candidates[slot];
    }
    return slot;
}

// Workgroup (chunk, direction block): each thread keeps the best point of
// one direction over the chunk.
@compute @workgroup_size(256)
fn extremes_partial(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let chunk = workgroup.x;
    let direction_index = workgroup.y * 256u + local;
    let direction = directions[direction_index].xyz;
    let count = pass_count();
    let start = chunk * CHUNK;
    var best = -3.402823466e+38;
    var best_index = 0xffffffffu;
    for (var tile = 0u; tile < CHUNK / 256u; tile += 1u) {
        let base = start + tile * 256u;
        workgroupBarrier();
        if base + local < count {
            point_tile[local] = point_at(pass_point(base + local));
        }
        workgroupBarrier();
        let available = min(256u, select(0u, count - base, base < count));
        for (var k = 0u; k < available; k += 1u) {
            let score = dot(point_tile[k], direction);
            if score > best {
                best = score;
                best_index = base + k;
            }
        }
    }
    if best_index != 0xffffffffu {
        best_index = pass_point(best_index);
    }
    partials[chunk * params.directions + direction_index] =
        vec2<u32>(bitcast<u32>(best), best_index);
}

@compute @workgroup_size(256)
fn extremes_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let direction_index = id.x;
    if direction_index >= params.directions {
        return;
    }
    var best = -3.402823466e+38;
    var best_index = 0xffffffffu;
    for (var chunk = 0u; chunk < params.chunk_count; chunk += 1u) {
        let entry = partials[chunk * params.directions + direction_index];
        let score = bitcast<f32>(entry.x);
        if entry.y != 0xffffffffu && (best_index == 0xffffffffu || score > best) {
            best = score;
            best_index = entry.y;
        }
    }
    extremes[direction_index] = best_index;
}

// Claims or finds the table slot of the point's coordinates (stored as
// index + 1, zero is empty) and keeps the smallest index per slot as
// `0xffffffff - index` under atomicMax (the cleared value 0 is neutral).
@compute @workgroup_size(256)
fn dedupe_insert(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let index = linear_index(workgroup, local);
    if index >= params.count {
        return;
    }
    let key = canonical_bits(index);
    var slot = mix(key.x ^ mix(key.y ^ mix(key.z))) & params.table_mask;
    var found = NO_SLOT;
    var probes = 0u;
    loop {
        if probes > params.table_mask {
            break;
        }
        let result = atomicCompareExchangeWeak(&table[slot], 0u, index + 1u);
        if result.exchanged {
            found = slot;
            break;
        }
        if result.old_value != 0u {
            if all(canonical_bits(result.old_value - 1u) == key) {
                found = slot;
                break;
            }
            slot = (slot + 1u) & params.table_mask;
            probes += 1u;
        }
    }
    slots[index] = found;
    if found != NO_SLOT {
        atomicMax(&first[found], 0xffffffffu - index);
    } else {
        // A full table cannot happen at twice the point count; report it.
        atomicAdd(&counters[2], 1u);
    }
}

@compute @workgroup_size(256)
fn dedupe_list(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let index = linear_index(workgroup, local);
    if index >= params.count {
        return;
    }
    let slot = slots[index];
    if slot == NO_SLOT {
        return;
    }
    let first_index = 0xffffffffu - atomicLoad(&first[slot]);
    if first_index != index {
        let at = atomicAdd(&counters[1], 1u);
        duplicates[at] = vec2<u32>(index, first_index);
    }
}

// The previous `classify`, kept for screens (`GpuConvexHull::
// with_tile_classify`): four points per thread (strided by 256) share every
// face read from workgroup memory, `FACE_TILES` tiles under barriers. FXC
// unrolls that barrier loop and takes about 27 s per variant.
@compute @workgroup_size(256)
fn classify_tiled(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let base = (workgroup.x + workgroup.y * params.classify_row) * 1024u + local;
    let slot = base + vec4<u32>(0u, 256u, 512u, 768u);
    let valid = slot < vec4<u32>(pass_count());
    var index = vec4<u32>(0u);
    var px = vec4<f32>(0.0);
    var py = vec4<f32>(0.0);
    var pz = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] {
            index[j] = pass_point(slot[j]);
            let p = point_at(index[j]);
            px[j] = p.x;
            py[j] = p.y;
            pz[j] = p.z;
        }
    }
    let norm = abs(px) + abs(py) + abs(pz);
    var cells = vec4<u32>(0u);
    for (var tile = 0u; tile < FACE_TILES; tile += 1u) {
        workgroupBarrier();
        face_tile[local] = faces[tile * 256u + local];
        workgroupBarrier();
        for (var k = 0u; k < 256u; k += 1u) {
            let face = face_tile[k];
            let value = face.plane.x * px + face.plane.y * py + face.plane.z * pz
                - vec4<f32>(face.plane.w);
            let margin = bitcast<f32>(face.aux.x) * norm + vec4<f32>(bitcast<f32>(face.aux.y));
            // Certified strictly inside only where value < -margin.
            cells |= select(vec4<u32>(face.aux.z), vec4<u32>(0u), value < -margin);
        }
    }
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] && cells[j] != 0u {
            if FINE {
                let at = atomicAdd(&counters[0], 1u);
                survivors[at] = vec2<u32>(index[j], cells[j]);
            } else {
                let at = atomicAdd(&counters[CANDIDATES], 1u);
                candidates[at] = index[j];
            }
        }
    }
}

// Cells a face gives each of four points: none where the point is certified
// strictly inside (value < -margin), the face's cells otherwise.
fn face_cells(
    face: HullFace,
    px: vec4<f32>,
    py: vec4<f32>,
    pz: vec4<f32>,
    norm: vec4<f32>,
) -> vec4<u32> {
    let value = face.plane.x * px + face.plane.y * py + face.plane.z * pz
        - vec4<f32>(face.plane.w);
    let margin = bitcast<f32>(face.aux.x) * norm + vec4<f32>(bitcast<f32>(face.aux.y));
    return select(vec4<u32>(face.aux.z), vec4<u32>(0u), value < -margin);
}

// Four points per thread (strided by 256); every thread reads the faces
// straight from storage (the whole workgroup reads the same face, a
// broadcast), eight per step with all loads before the tests so they
// overlap. There is no workgroup memory and no barrier, and the loop bound
// is the uniform face count, so FXC compiles it in a fraction of a second.
// The face buffer is padded to whole tiles of 256 with faces that carry no
// cells, so the last step may read padding. The coarse pass stops once each
// of the thread's points has a cell: one uncertified face makes a
// candidate, and later faces cannot take that away.
@compute @workgroup_size(256)
fn classify(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let base = (workgroup.x + workgroup.y * params.classify_row) * 1024u + local;
    let slot = base + vec4<u32>(0u, 256u, 512u, 768u);
    let valid = slot < vec4<u32>(pass_count());
    var index = vec4<u32>(0u);
    var px = vec4<f32>(0.0);
    var py = vec4<f32>(0.0);
    var pz = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] {
            index[j] = pass_point(slot[j]);
            let p = point_at(index[j]);
            px[j] = p.x;
            py[j] = p.y;
            pz[j] = p.z;
        }
    }
    let norm = abs(px) + abs(py) + abs(pz);
    var cells = vec4<u32>(0u);
    if any(valid) {
        let steps = (params.face_count + 8u - 1u) / 8u;
        for (var step = 0u; step < steps; step += 1u) {
            let k = step * 8u;
            let f0 = faces[k + 0u];
            let f1 = faces[k + 1u];
            let f2 = faces[k + 2u];
            let f3 = faces[k + 3u];
            let f4 = faces[k + 4u];
            let f5 = faces[k + 5u];
            let f6 = faces[k + 6u];
            let f7 = faces[k + 7u];
            cells |= face_cells(f0, px, py, pz, norm)
                | face_cells(f1, px, py, pz, norm)
                | face_cells(f2, px, py, pz, norm)
                | face_cells(f3, px, py, pz, norm)
                | face_cells(f4, px, py, pz, norm)
                | face_cells(f5, px, py, pz, norm)
                | face_cells(f6, px, py, pz, norm)
                | face_cells(f7, px, py, pz, norm);
            if !FINE && all((cells != vec4<u32>(0u)) | !valid) {
                break;
            }
        }
    }
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] && cells[j] != 0u {
            if FINE {
                let at = atomicAdd(&counters[0], 1u);
                survivors[at] = vec2<u32>(index[j], cells[j]);
            } else {
                let at = atomicAdd(&counters[CANDIDATES], 1u);
                candidates[at] = index[j];
            }
        }
    }
}
