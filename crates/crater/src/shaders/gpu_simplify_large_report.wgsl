@group(0) @binding(9) var<storage,read_write> displacement:array<vec2u>;
@group(0) @binding(10) var<uniform> slab:vec4u;
// Variable-length public report stored in ordinary u32 words. Binary64 values
// are serialized with their high word first. Logical rows are always in source order.
struct ReportConfig { vertices:u32, edges:u32, faces:u32, collapses:u32 }
@group(0) @binding(0) var<uniform> cfg:ReportConfig;
@group(0) @binding(1) var<storage,read> source_xyz:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> source_tri:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> xyz:array<u32>;
@group(0) @binding(4) var<storage,read> triangles:array<u32>;
@group(0) @binding(5) var<storage,read> history:array<u32>;
@group(0) @binding(6) var<storage,read_write> report:array<u32>;
@group(0) @binding(7) var<storage,read_write> temp:array<u32>;

const EMPTY:u32=0xffffffffu;
const HEADER:u32=64u;
const ONE=vec2<u32>(0x3ff00000u,0u);
const ZERO=vec2<u32>(0u);
fn reps()->u32{return HEADER+cfg.vertices;}
fn members_offsets()->u32{return reps()+cfg.vertices;}
fn members()->u32{return members_offsets()+cfg.vertices+1u;}
fn contribution_offsets()->u32{return members()+cfg.vertices;}
fn contribution_words()->u32{return contribution_offsets()+cfg.vertices+1u;}
fn source_face_map()->u32{return contribution_words()+3u*cfg.vertices;}
fn face_sources()->u32{return source_face_map()+cfg.faces;}
fn removals()->u32{return face_sources()+cfg.faces;}
fn write_double(offset:u32,value:vec2<u32>){report[offset]=value.x;report[offset+1u]=value.y;}
fn scratch_double(offset:u32)->vec2<u32>{return vec2<u32>(temp[offset],temp[offset+1u]);}
fn set_scratch_double(offset:u32,value:vec2<u32>){temp[offset]=value.x;temp[offset+1u]=value.y;}
fn event_double(offset:u32)->vec2<u32>{return vec2<u32>(history[offset],history[offset+1u]);}

// Each reverse-chronological tile has at most 32 parents and 64
// children. A child belongs to only one parent in the contraction tree.
// Follow only dependencies inside this tile. An older tile always starts
// after its newer ancestors have committed their rounded products.
var<workgroup> tile_ids: array<u32, 32>;
var<workgroup> tile_depth: atomic<u32>;
var<workgroup> shared_count: u32;
var<workgroup> row_bits: array<atomic<u32>, 2>;

fn expand_weights(v: u32, n: u32, children: u32, weights: u32, lane: u32) {
    let event = lane / 2u;
    let side = lane % 2u;
    let stop = min(n, slab.y);
    for (var first = slab.x; first < stop; first += 32u) {
        if lane < 32u { tile_ids[lane] = EMPTY; }
        if lane == 0u { atomicStore(&tile_depth, 0u); }
        workgroupBarrier();
        let valid = first + event < stop;
        let rank = n - 1u - first - event;
        var child = 0u;
        var factor = ZERO;
        if valid {
            child = temp[children + 2u * rank + side];
            let below = v + n - 1u - first - child;
            if below < 32u && first + below < stop { tile_ids[below] = event; }
            factor = event_double(16u + 8u * rank + 4u);
            if side == 0u { factor = f64_sub(ONE, factor); }
        }
        workgroupBarrier();
        var depth = 0u;
        if valid {
            var parent = tile_ids[event];
            while parent < 32u {
                depth++;
                parent = tile_ids[parent];
            }
            if depth != 0u { atomicMax(&tile_depth, depth); }
        }
        workgroupBarrier();
        if lane == 0u { shared_count = atomicLoad(&tile_depth); }
        let last = workgroupUniformLoad(&shared_count);
        for (var layer = 0u; layer <= last; layer++) {
            if valid && depth == layer {
                let parent_weight = scratch_double(weights + 2u * (v + rank));
                set_scratch_double(weights + 2u * child, f64_mul(parent_weight, factor));
            }
            storageBarrier();
        }
    }
}

// A removal row is compacted at or before its source. Read each whole tile
// before any write to keep the in-place stable order across all masks.
fn compact_face_rows(f: u32, track: u32, lane: u32) {
    var kept = temp[track + 1u];
    var gone = temp[track + 2u];
    let stop = min(f, slab.y);
    for (var first = slab.x; first < stop; first += 64u) {
        if lane < 2u { atomicStore(&row_bits[lane], 0u); }
        workgroupBarrier();
        let i = first + lane;
        let half = lane / 32u;
        let bit = 1u << (lane % 32u);
        var row = vec4u(0u);
        if i < stop {
            let src = removals() + 4u * i;
            row = vec4u(report[src],report[src + 1u],report[src + 2u],report[src + 3u]);
            if row.y != 0u { atomicOr(&row_bits[half], bit); }
        }
        storageBarrier();
        workgroupBarrier();
        let lower = atomicLoad(&row_bits[0]);
        let upper = atomicLoad(&row_bits[1]);
        let prior = select(0u, countOneBits(lower), half == 1u)
            + countOneBits(select(lower, upper, half == 1u) & (bit - 1u));
        let losses = countOneBits(lower) + countOneBits(upper);
        if i < stop {
            if row.y != 0u {
                report[source_face_map() + i] = EMPTY;
                let dst = removals() + 4u * (gone + prior);
                for (var j = 0u; j < 4u; j++) { report[dst + j] = row[j]; }
            } else {
                let dst = kept + lane - prior;
                report[source_face_map() + i] = dst;
                report[face_sources() + dst] = i;
            }
        }
        gone += losses;
        kept += min(64u, stop - first) - losses;
        workgroupBarrier();
    }
    if lane == 0u {
        temp[track + 1u] = kept;
        temp[track + 2u] = gone;
    }
}

// The child of each endpoint is the most recent node that retained it.
// Earlier tiles already committed their nodes. Find the last writer inside
// this tile and commit only the final node for each endpoint.
fn link_nodes(v: u32, n: u32, nodes: u32, children: u32, lane: u32) {
    let stop = min(n, slab.y);
    for (var first = slab.x; first < stop; first += 32u) {
        let index = first + lane;
        let valid = index < stop && lane < 32u;
        var low = EMPTY;
        var high = EMPTY;
        var pair = vec2<u32>(0u);
        if valid {
            low = history[16u + 8u * index];
            high = history[17u + 8u * index];
            pair = vec2<u32>(temp[nodes + low], temp[nodes + high]);
        }
        if lane < 32u { tile_ids[lane] = low; }
        workgroupBarrier();
        var last = valid;
        if valid {
            for (var j = 0u; j < 32u; j++) {
                let key = tile_ids[j];
                if j < lane {
                    if key == low { pair.x = v + first + j; }
                    if key == high { pair.y = v + first + j; }
                } else if j > lane && key == low { last = false; }
            }
        }
        storageBarrier();
        if valid {
            temp[children + 2u * index] = pair.x;
            temp[children + 2u * index + 1u] = pair.y;
            if last { temp[nodes + low] = v + index; }
        }
        storageBarrier();
        workgroupBarrier();
    }
}

// A contraction retains the smaller ID. Earlier rows already hold their
// final representative, so a parent walk within a tile is bounded by 32.
fn enumerate_roots(v: u32, nodes: u32, weights: u32, track: u32, lane: u32) {
    let stop = min(v, slab.y);
    var base = temp[track];
    for (var first = slab.x; first < stop; first += 32u) {
        let index = first + lane;
        let valid = index < stop && lane < 32u;
        if lane == 0u { atomicStore(&row_bits[0], 0u); }
        workgroupBarrier();
        var root = index;
        if valid {
            loop {
                let parent = temp[root];
                if parent == root { break; }
                root = parent;
                if root < first {
                    root = temp[root];
                    break;
                }
            }
            if root == index { atomicOr(&row_bits[0], 1u << (lane & 31u)); }
        }
        storageBarrier();
        workgroupBarrier();
        let mask = atomicLoad(&row_bits[0]);
        if valid {
            var output = 0u;
            if root < first { output = report[HEADER + root]; }
            else { output = base + countOneBits(mask & ((1u << (root - first)) - 1u)); }
            if root == index {
                report[reps() + output] = index;
                set_scratch_double(weights + 2u * temp[nodes + index], ONE);
            }
            report[HEADER + index] = output;
            temp[index] = root;
        }
        base += countOneBits(mask);
        storageBarrier();
        workgroupBarrier();
    }
    if lane == 0u { temp[track] = base; }
}

// Count members and nonzero contributors together. In the emit pass,
// each item takes its stable source-order rank within the tile. A single
// writer per cluster advances both cursors after all old reads complete.
fn cluster_rows(v: u32, weights: u32, cursor: u32, emit: bool, lane: u32) {
    let stop = min(v, slab.y);
    for (var first = slab.x; first < stop; first += 32u) {
        let index = first + lane;
        let valid = index < stop && lane < 32u;
        if lane == 0u { atomicStore(&row_bits[0], 0u); }
        workgroupBarrier();
        var id = EMPTY;
        var weight = ZERO;
        var contributes = false;
        var start = vec2<u32>(0u);
        if valid {
            id = report[HEADER + index];
            weight = scratch_double(weights + 2u * index);
            contributes = !u64_is_zero(f64_magnitude(weight));
            if contributes { atomicOr(&row_bits[0], 1u << (lane & 31u)); }
            if emit { start = vec2<u32>(temp[cursor + id], temp[cursor + v + id]); }
        }
        if lane < 32u { tile_ids[lane] = id; }
        workgroupBarrier();
        storageBarrier();
        let nonzero = atomicLoad(&row_bits[0]);
        if valid {
            var matches = 0u;
            for (var j = 0u; j < 32u; j++) {
                if tile_ids[j] == id { matches |= 1u << j; }
            }
            let before = matches & ((1u << (lane & 31u)) - 1u);
            let last = (31u - countLeadingZeros(matches)) == lane;
            if emit {
                let item = start.x + countOneBits(before);
                let contribution = start.y + countOneBits(before & nonzero);
                report[members() + item] = index;
                if contributes {
                    let dst = contribution_words() + 3u * contribution;
                    report[dst] = index;
                    write_double(dst + 1u, weight);
                }
                if last {
                    temp[cursor + id] = item + 1u;
                    temp[cursor + v + id] = contribution + u32(contributes);
                }
            } else if last {
                report[members_offsets() + 1u + id] += countOneBits(matches);
                report[contribution_offsets() + 1u + id] += countOneBits(matches & nonzero);
            }
        }
        storageBarrier();
        workgroupBarrier();
    }
}

var<workgroup> prefix: array<vec2<u32>, 16>;
fn cluster_offsets(v: u32, cursor: u32, count: u32, lane: u32) {
    let stop = min(count, slab.y);
    let members_start = members_offsets();
    let weights_start = contribution_offsets();
    for (var first = slab.x; first < stop; first += 16u) {
        let index = first + lane;
        let valid = lane < 16u && index < stop;
        var own = vec2<u32>(0u);
        if valid {
            own = vec2<u32>(report[members_start + index + 1u], report[weights_start + index + 1u]);
        }
        let base = vec2<u32>(report[members_start + first], report[weights_start + first]);
        var total = own;
        if lane < 16u { prefix[lane] = own; }
        workgroupBarrier();
        for (var step = 1u; step < 16u; step <<= 1u) {
            if lane >= step && lane < 16u { total += prefix[lane - step]; }
            workgroupBarrier();
            if lane < 16u { prefix[lane] = total; }
            workgroupBarrier();
        }
        if valid {
            let end = base + total;
            temp[cursor + index] = end.x - own.x;
            temp[cursor + v + index] = end.y - own.y;
            report[members_start + index + 1u] = end.x;
            report[weights_start + index + 1u] = end.y;
        }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn report_maps(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { shared_count = select(EMPTY, history[1], history[9] != 0u); }
    let n = workgroupUniformLoad(&shared_count);
    if n == EMPTY { return; }
    let v = cfg.vertices;
    let f = cfg.faces;
    let nodes = v;
    let children = nodes + v;
    let weights = children + 2u * cfg.collapses;
    let cursor = weights + 2u * (v + cfg.collapses);
    let track = arrayLength(&temp) - 3u;
    if slab.z == 0u {
        if lane == 0u && slab.x == 0u {
            report[0]=0x31525343u;
            report[1]=v;report[2]=f;report[3]=history[8];report[4]=history[9];
            report[5]=f-2u*cfg.collapses;report[6]=history[0];report[7]=n+history[2]+history[3]+history[4];
            report[8]=n;report[18]=history[11];report[19]=history[3];report[20]=history[2];report[22]=history[4];
            // All other constraint, locus, topological defect and rejection counts are zero
            // on this certified closed manifold. The result buffer is cleared before use.
        }
        for (var j = slab.x + lane; j < min(v, slab.y); j += 64u) {
            temp[j] = j;
            temp[nodes + j] = j;
        }
        return;
    }
    if slab.z == 1u {
        for (var k = slab.x + lane; k < min(n, slab.y); k += 64u) {
            let e = 16u + 8u * k;
            let low = history[e];
            let high = history[e + 1u];
            temp[high] = low;
            for (var j = 0u; j < 2u; j++) {
                let face = history[e + 2u + j];
                let dst = removals() + 4u * face;
                report[dst] = face;
                report[dst + 1u] = k + 1u;
                report[dst + 2u] = low;
                report[dst + 3u] = high;
            }
        }
        link_nodes(v, n, nodes, children, lane);
        return;
    }
    if slab.z == 3u {
        expand_weights(v, n, children, weights, lane);
        return;
    }
    if slab.z == 7u {
        compact_face_rows(f, track, lane);
        return;
    }
    if slab.z == 8u {
        let first = max(temp[track + 2u], slab.x);
        for (var i = first + lane; i < min(f, slab.y); i += 64u) {
            let at = removals() + 4u * i;
            for (var j = 0u; j < 4u; j++) { report[at + j] = 0u; }
        }
        return;
    }
    if slab.z == 2u {
        enumerate_roots(v, nodes, weights, track, lane);
    } else if slab.z == 4u || slab.z == 6u {
        cluster_rows(v, weights, cursor, slab.z == 6u, lane);
    } else if slab.z == 5u {
        if lane == 0u { shared_count = temp[track]; }
        let count = workgroupUniformLoad(&shared_count);
        cluster_offsets(v, cursor, count, lane);
    }
}

struct TermProgram {
    instructions:u32, area:u32, volume:u32, rotated_volume:u32,
    ops:array<vec4<u32>,64>,
}
@group(0) @binding(8) var<uniform> program:TermProgram;
fn position_bits(index:u32,output:bool)->vec3<u32>{
 if output {let j=3u*index;return vec3<u32>(xyz[j],xyz[j+1u],xyz[j+2u]);}
 return source_xyz[index].xyz;
}
fn triangle_ids(face:u32,output:bool)->vec3<u32>{
 if output {let j=3u*face;return vec3<u32>(triangles[j],triangles[j+1u],triangles[j+2u]);}
 return source_tri[face].xyz;
}
fn arithmetic(op:u32,a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 switch op {case 0u:{return f64_add(a,b);}case 1u:{return f64_sub(a,b);}
 case 2u:{return f64_mul(a,b);}case 3u:{return f64_div(a,b);}default:{return f64_sqrt(a);}}
}
fn terms(face:u32,out_mesh:bool,off:u32){
 let ids=triangle_ids(face,out_mesh);
 var regs:array<vec2<u32>,128>;
 var first=0u;if ids.y<ids.x && ids.y<=ids.z{first=1u;}else if ids.z<ids.x && ids.z<ids.y{first=2u;}
 for(var corner=0u;corner<3u;corner++){
   let p=position_bits(ids[corner],out_mesh);
   for(var j=0u;j<3u;j++){let val=f64_from_f32_bits(p[j]);regs[3u*corner+j]=val;regs[9u+3u*((corner+3u-first)%3u)+j]=val;}
 }
 regs[18]=vec2<u32>(0x3fe00000u,0u);regs[19]=vec2<u32>(0x40180000u,0u);
 for(var pc=0u;pc<program.instructions;pc++){
   let instruction=program.ops[pc/4u][pc%4u];
   regs[(instruction>>8u)&255u]=arithmetic(instruction&255u,regs[(instruction>>16u)&255u],regs[instruction>>24u]);
 }
 set_scratch_double(off,regs[program.area]);set_scratch_double(off+2u,regs[program.volume]);set_scratch_double(off+4u,regs[program.rotated_volume]);
}
@compute @workgroup_size(64)
fn report_terms(@builtin(global_invocation_id)id:vec3<u32>){
 if history[9]==0u{return;}
 let i=slab.x+id.x;
 if i<cfg.faces{terms(i,false,6u*i);}
 if i<history[9]{terms(i,true,6u*(cfg.faces+i));}
 if i<cfg.vertices{
   let a=position_bits(i,false);let b=position_bits(report[HEADER+i],true);
   var sq=ZERO;
   for(var j=0u;j<3u;j++){
      let d=f64_sub(f64_from_f32_bits(a[j]),f64_from_f32_bits(b[j]));
      let v=f64_mul(d,d);if j==0u{sq=v;}else{sq=f64_add(sq,v);}
   }
   displacement[i]=f64_sqrt(sq);
 }
}
// Eight independent ordered sums. If every partial sum stays within
// the same binary64 exponent interval, its ulp is constant. Away from
// half-ulp ties, each rounded addition is then a fixed signed integer
// increment. Only those increments can be combined out of order.
var<workgroup> partial_sums: array<vec2<u32>, 8>;
var<workgroup> increments: array<vec2<u32>, 64>;
var<workgroup> sample_max: array<vec2<u32>, 16>;
var<workgroup> ordered: array<atomic<u32>, 8>;

fn increment(sum: vec2<u32>, value: vec2<u32>, row: u32) -> vec2<u32> {
    let e = (sum.x >> 20u) & 2047u;
    let f = (value.x >> 20u) & 2047u;
    if e == 0u || e == 2047u {
        atomicStore(&ordered[row], 1u);
        return ZERO;
    }
    if u64_is_zero(f64_magnitude(value)) { return ZERO; }
    let depth = e - f;
    if f == 0u || f >= e || depth < 6u {
        atomicStore(&ordered[row], 1u);
        return ZERO;
    }
    // Eight additions can move the sum by less than 2^(56-depth)
    // ulps plus four rounding ulps. The high fraction word measures
    // distance to each exponent boundary in units of 2^32 ulps.
    let high = sum.x & 0xfffffu;
    let room = min(high, 0xfffffu - high);
    if room <= (1u << (24u - min(24u, depth))) {
        atomicStore(&ordered[row], 1u);
        return ZERO;
    }
    let sig = vec2<u32>(0x100000u | (value.x & 0xfffffu), value.y);
    let guarded = u64_shr_jam_flat(sig, depth - 2u);
    let tail = guarded.y & 3u;
    if tail == 2u {
        atomicStore(&ordered[row], 1u);
        return ZERO;
    }
    let body = vec2<u32>(guarded.x >> 2u, (guarded.x << 30u) | (guarded.y >> 2u));
    let delta = u64_add(body, vec2<u32>(0u, u32(tail == 3u)));
    return select(delta, u64_sub(ZERO, delta), ((sum.x ^ value.x) >> 31u) != 0u);
}

@compute @workgroup_size(64)
fn report_totals(@builtin(local_invocation_index) lane: u32) {
    let row = lane / 8u;
    let part = lane % 8u;
    let metric = select(2u + row, 1u, row == 0u);
    let offset = 34u + 2u * metric;
    let end_faces = history[9];
    var count = history[1];
    if row == 1u { count = cfg.vertices; }
    if row >= 2u { count = select(cfg.faces, end_faces, (row & 1u) != 0u); }
    let stop = select(0u, min(count, slab.y), end_faces != 0u);
    var largest = ZERO;
    if part == 0u {
        atomicStore(&ordered[row], 0u);
        partial_sums[row] = ZERO;
        if slab.x > 0u && slab.x < stop {
            partial_sums[row] = vec2<u32>(report[offset], report[offset + 1u]);
            if row < 2u { largest = vec2<u32>(report[offset - 2u], report[offset - 1u]); }
        }
    }
    workgroupBarrier();
    for (var first = slab.x; first < slab.y; first += 8u) {
        let i = first + part;
        var value = ZERO;
        var peak = ZERO;
        if i < stop {
            if row == 0u {
                value = event_double(16u + 8u * i + 6u);
                peak = value;
            } else if row == 1u {
                peak = displacement[i];
                value = f64_mul(peak, peak);
            } else {
                let side = row & 1u;
                value = scratch_double(6u * (side * cfg.faces + i) + 2u * ((row - 2u) / 2u));
            }
            increments[lane] = increment(partial_sums[row], value, row);
        } else {
            increments[lane] = ZERO;
        }
        if row < 2u { sample_max[lane] = peak; }
        workgroupBarrier();
        for (var width = 4u; width > 0u; width >>= 1u) {
            if part < width {
                increments[lane] = u64_add(increments[lane], increments[lane + width]);
                if row < 2u {
                    let prior = sample_max[lane];
                    let next = sample_max[lane + width];
                    sample_max[lane] = select(prior, next, u64_lt(prior, next));
                }
            }
            workgroupBarrier();
        }
        let serial = atomicLoad(&ordered[row]) != 0u;
        if serial { increments[lane] = value; }
        if part == 0u && first < stop {
            if !serial { partial_sums[row] = u64_add(partial_sums[row], increments[lane]); }
            if row < 2u && u64_lt(largest, sample_max[lane]) { largest = sample_max[lane]; }
        }
        workgroupBarrier();
        if part == 0u && serial {
            var total = partial_sums[row];
            for (var j = 0u; j < 8u && first + j < stop; j++) {
                let addend = increments[lane + j];
                let fast = f64_add_normal(total, addend);
                if fast.ok { total = fast.value; }
                else { total = f64_add(total, addend); }
            }
            partial_sums[row] = total;
            atomicStore(&ordered[row], 0u);
        }
        workgroupBarrier();
    }
    if part == 0u && slab.x < stop {
        var sum = partial_sums[row];
        if row == 1u && stop == count { sum = f64_sqrt(f64_div(sum, f64_from_u32(count))); }
        write_double(offset, sum);
        if row < 2u { write_double(offset - 2u, largest); }
    }
}

// XXH3-128 with its standard default secret and zero seed. The input consists
// of two little-endian u64 counts, packed XYZ words and packed triangle IDs.
// Every admitted closed mesh has at least four vertices and four triangles.
const P1=vec2<u32>(0x9e3779b1u,0x85ebca87u);
const P2=vec2<u32>(0xc2b2ae3du,0x27d4eb4fu);
const P3=vec2<u32>(0x165667b1u,0x9e3779f9u);
const P4=vec2<u32>(0x85ebca77u,0xc2b2ae63u);
const P5=vec2<u32>(0x27d4eb2fu,0x165667c5u);
const P32A=0x9e3779b1u;
const P32B=0x85ebca77u;
const P32C=0xc2b2ae3du;
const SECRET=array<u32,48>(0x396cfeb8u,0xbe4ba423u,0x2c81017cu,0x1cad21f7u,0xe96dd4deu,0xdb979083u,0xa4a44072u,0x1f67b3b7u,0x4ee679cbu,0x78e5c0ccu,0x7dd05a82u,0x2172ffccu,0x744608b8u,0x8e2443f7u,0xe69035e0u,0x4c263a81u,0xbb52283cu,0xcb00c391u,0x8b65d088u,0xa32e531bu,0x97486471u,0x4ef90da2u,0x46ef1938u,0xd8acdea9u,0x3f76faa8u,0x3f349ce3u,0xc7bbdcf9u,0x1d4f0bc7u,0x4be0518au,0x3159b4cdu,0xc97e9fc8u,0x647378d9u,0x83acc5eau,0xc3ebd334u,0xffa081c5u,0xeb6313fau,0x51dd0d17u,0x49daf0b7u,0x265516d3u,0x9e68d429u,0x58be162bu,0xfca1477du,0xd1b8f88fu,0xce31d07au,0x8f3acb45u,0x28041695u,0xcafbd7afu,0x7e404bbbu);
fn h_mul32(a:u32,b:u32)->vec2<u32>{
 let a0=a&65535u;let a1=a>>16u;let b0=b&65535u;let b1=b>>16u;
 let low=a0*b0;let t=a1*b0+(low>>16u);let m=(t&65535u)+a0*b1;
 return vec2<u32>(a1*b1+(t>>16u)+(m>>16u),(m<<16u)|(low&65535u));
}
fn h_mul(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{let c=h_mul32(a.y,b.y);return vec2<u32>(c.x+a.x*b.y+a.y*b.x,c.y);}
fn h_fold(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 let p=h_mul32(a.y,b.y);let q=h_mul32(a.x,b.y);let r=h_mul32(a.y,b.x);let t=h_mul32(a.x,b.x);
 let m=u64_add(u64_add(vec2<u32>(0u,p.x),vec2<u32>(0u,q.y)),vec2<u32>(0u,r.y));
 let high=u64_add(u64_add(u64_add(t,vec2<u32>(0u,q.x)),vec2<u32>(0u,r.x)),vec2<u32>(0u,m.x));
 return high^vec2<u32>(m.y,p.y);
}
fn h_avalanche(x:vec2<u32>)->vec2<u32>{let a=h_mul(x^u64_shr(x,37u),vec2<u32>(0x16566791u,0x9e3779f9u));return a^u64_shr(a,32u);}
fn secret_word(p:u32)->u32{let word=SECRET[p/4u];let b=8u*(p%4u);if b==0u{return word;}return (word>>b)|(SECRET[p/4u+1u]<<(32u-b));}
fn secret64(p:u32)->vec2<u32>{return vec2<u32>(secret_word(p+4u),secret_word(p));}
fn mesh_word(i:u32)->u32{
 if i==0u{return history[8];}if i==2u{return history[9];}if i<4u{return 0u;}
 let j=i-4u;if j<3u*history[8]{return xyz[j];}return triangles[j-3u*history[8]];
}
fn mesh_u64(p:u32)->vec2<u32>{return vec2<u32>(mesh_word(p/4u+1u),mesh_word(p/4u));}
fn h_mix16(p:u32,k:u32)->vec2<u32>{return h_fold(mesh_u64(p)^secret64(k),mesh_u64(p+8u)^secret64(k+8u));}
fn h_mix32(out:ptr<function,array<vec2<u32>,2>>,i:u32,j:u32,k:u32){
 (*out)[0]=u64_add((*out)[0],h_mix16(i,k))^u64_add(mesh_u64(j),mesh_u64(j+8u));
 (*out)[1]=u64_add((*out)[1],h_mix16(j,k+16u))^u64_add(mesh_u64(i),mesh_u64(i+8u));
}
fn h_short(len:u32)->array<vec2<u32>,2>{
 let size=vec2<u32>(0u,len);var val=array<vec2<u32>,2>(h_mul(size,P1),ZERO);
 if len<=128u{
   if len>96u{h_mix32(&val,48u,len-64u,96u);}
   if len>64u{h_mix32(&val,32u,len-48u,64u);}
   if len>32u{h_mix32(&val,16u,len-32u,32u);}
   h_mix32(&val,0u,len-16u,0u);
 }else{
   for(var n=0u;n<4u;n++){h_mix32(&val,32u*n,32u*n+16u,32u*n);}
   val[0]=h_avalanche(val[0]);val[1]=h_avalanche(val[1]);
   for(var n=4u;n<len/32u;n++){h_mix32(&val,32u*n,32u*n+16u,3u+32u*(n-4u));}
   h_mix32(&val,len-16u,len-32u,103u);
 }
 let lo=h_avalanche(u64_add(val[0],val[1]));let hi=h_avalanche(u64_add(u64_add(h_mul(val[0],P1),h_mul(val[1],P4)),h_mul(size,P2)));
 return array<vec2<u32>,2>(lo,u64_sub(ZERO,hi));
}
fn h_merge(acc:ptr<function,array<vec2<u32>,8>>,key:u32,start:vec2<u32>)->vec2<u32>{
 var x=start;for(var j=0u;j<8u;j+=2u){x=u64_add(x,h_fold((*acc)[j]^secret64(key+8u*j),(*acc)[j+1u]^secret64(key+8u*(j+1u))));}
 return h_avalanche(x);
}
// Each XXH3 accumulator receives its own keyed product and the adjacent
// input word. The eight streams meet only at the final merge.
var<workgroup> stream: array<vec2<u32>, 8>;
var<workgroup> encoded_bytes: u32;
fn h_update(acc: vec2<u32>, off: u32, key: u32, lane: u32) -> vec2<u32> {
    let d = mesh_u64(off + 8u * lane);
    let k = d ^ secret64(key + 8u * lane);
    let adjacent = mesh_u64(off + 8u * (lane ^ 1u));
    return u64_add(u64_add(acc, adjacent), h_mul32(k.y, k.x));
}
@compute @workgroup_size(8)
fn report_fingerprint(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        encoded_bytes = select(0u, 16u + 12u * (history[8] + history[9]), history[9] != 0u);
    }
    let len = workgroupUniformLoad(&encoded_bytes);
    if len == 0u { return; }
    if len <= 240u {
        if lane == 0u && slab.x == 0u {
            let digest = h_short(len);
            write_double(60u, digest[1]);
            write_double(62u, digest[0]);
        }
        return;
    }
    let stripes = (len - 1u) / 64u;
    if slab.x >= stripes { return; }
    let stop = min(stripes, slab.y);
    let start = array<vec2<u32>, 8>(vec2u(0u, P32C), P1, P2, P3, P4, vec2u(0u, P32B), P5, vec2u(0u, P32A));
    var acc = start[lane];
    if slab.x > 0u { acc = scratch_double(2u * lane); }
    for (var i = slab.x; i < stop; i++) {
        acc = h_update(acc, 64u * i, 8u * (i % 16u), lane);
        if i % 16u == 15u {
            acc = h_mul((acc ^ u64_shr(acc, 47u)) ^ secret64(128u + lane * 8u), vec2u(0u, P32A));
        }
    }
    if stop < stripes { set_scratch_double(2u * lane, acc); return; }
    stream[lane] = h_update(acc, len - 64u, 121u, lane);
    workgroupBarrier();
    if lane == 0u {
        var states = stream;
        let size = vec2u(0u, len);
        write_double(60u, h_merge(&states, 117u, ~h_mul(size, P2)));
        write_double(62u, h_merge(&states, 11u, h_mul(size, P1)));
    }
}
