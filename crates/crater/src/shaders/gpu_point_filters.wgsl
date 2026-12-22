// Point-cloud voxel downsampling and exact-duplicate consolidation with the
// CPU `pointcloud_filters` results (appended to gpu_softf64.wgsl).
//
// Every sample gets a key: the exact f64 voxel cell floor((p - origin) /
// size) as three i64 (`voxel_keys`, soft f64), or its position bits (plus
// its normal bits for `ExactBits`). `insert` groups equal keys in an open
// addressing table of sample+1 values; a slot ends holding its group's
// lowest sample (atomicMin). Ranking those heads in sample order (block
// scan) numbers the outputs in order of their first source, the CPU output
// order. A stable LSD radix sort of (output, sample) by output, 8 bits per
// pass, lists each output's sources ascending (CSR); `offsets` marks the
// rows and `represent_*` writes each output's position/representative,
// with the CPU's sequential compensated f64 centroid in soft f64.
// Passes: [voxel_keys] insert heads scan(3) assign {radix_hist scan(3)
// radix_scatter}x P offsets represent_*; ExactBits adds count_positions and
// work_reduce for the CPU's neighbor-work bound.

struct Params {
    // n, table mask, mode (0 positions, 1 positions+normals, 2 voxel), policy
    // (0 centroid, 1 first source, 2 nearest to centroid)
    counts: vec4<u32>,
    // origin x (hi, lo), y (hi, lo)
    origin_xy: vec4<u32>,
    // origin z (hi, lo), voxel size (hi, lo)
    origin_z_size: vec4<u32>,
    // 1024-sample blocks, has normals
    extra: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Radix pass: x = digit shift, y = blocks.
@group(0) @binding(1) var<uniform> pass_params: vec4<u32>;
@group(0) @binding(2) var<storage, read> points: array<u32>;
@group(0) @binding(3) var<storage, read> normals: array<u32>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> group_slot: array<u32>;
@group(0) @binding(7) var<storage, read_write> ranks: array<u32>;
@group(0) @binding(8) var<storage, read_write> scan_data: array<u32>;
@group(0) @binding(9) var<storage, read_write> scan_sums: array<u32>;
@group(0) @binding(10) var<storage, read> head_sums: array<u32>;
@group(0) @binding(11) var<storage, read_write> source_to_output: array<u32>;
@group(0) @binding(12) var<storage, read> radix_keys_in: array<u32>;
@group(0) @binding(13) var<storage, read> radix_values_in: array<u32>;
@group(0) @binding(14) var<storage, read_write> radix_keys_out: array<u32>;
@group(0) @binding(15) var<storage, read_write> radix_values_out: array<u32>;
@group(0) @binding(16) var<storage, read> histogram: array<u32>;
@group(0) @binding(17) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(18) var<storage, read> sources: array<u32>;
@group(0) @binding(19) var<storage, read_write> out_points: array<u32>;
@group(0) @binding(20) var<storage, read_write> out_cells: array<u32>;
@group(0) @binding(21) var<storage, read_write> out_representatives: array<u32>;
@group(0) @binding(22) var<storage, read_write> out_normals: array<u32>;
// Status: first voxel overflow (3 * sample + axis), then position-group
// work (low, high) for ExactBits or the long-voxel count for voxels, then
// an exhausted-probe flag.
@group(0) @binding(23) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(24) var<storage, read_write> position_counts: array<atomic<u32>>;
// Download packing: a head bit per sample, the outputs of the non-head
// samples in source order, then the non-head sources in row order.
@group(0) @binding(25) var<storage, read_write> packed: array<u32>;
// Voxels longer than LONG_VOXEL: (output, first row position, row end).
@group(0) @binding(26) var<storage, read_write> long_voxels: array<u32>;

const BLOCK: u32 = 1024u;
// Longest voxel whose centroid one invocation sums; the host finishes
// longer ones, so no dispatch runs a sequential chain long enough to reach
// a driver watchdog.
const LONG_VOXEL: u32 = 2048u;

fn thread_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

fn block_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>) -> u32 {
    return workgroup_id.x + workgroup_id.y * workgroups.x;
}

fn sample_count() -> u32 {
    return params.counts.x;
}

// ---------------------------------------------------------------- keys

@compute @workgroup_size(256)
fn voxel_keys(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i >= sample_count() {
        return;
    }
    let origin = array<vec2<u32>, 3>(
        params.origin_xy.xy,
        params.origin_xy.zw,
        params.origin_z_size.xy,
    );
    let size = params.origin_z_size.zw;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let coordinate = f64_div(
            f64_sub(f64_from_f32_bits(points[i * 3u + axis]), origin[axis]),
            size,
        );
        let cell = f64_floor_i64(coordinate);
        if !cell.ok {
            atomicMin(&status[0], i * 3u + axis);
        }
        keys[i * 6u + axis * 2u] = cell.value.x;
        keys[i * 6u + axis * 2u + 1u] = cell.value.y;
    }
}

fn key_words(mode: u32) -> u32 {
    return select(6u, 3u, mode == 0u);
}

fn key_word(mode: u32, i: u32, w: u32) -> u32 {
    if mode == 2u {
        return keys[i * 6u + w];
    }
    if w < 3u {
        return points[i * 3u + w];
    }
    return normals[i * 3u + w - 3u];
}

fn same_key(mode: u32, a: u32, b: u32) -> bool {
    for (var w = 0u; w < key_words(mode); w += 1u) {
        if key_word(mode, a, w) != key_word(mode, b, w) {
            return false;
        }
    }
    return true;
}

fn key_hash(mode: u32, i: u32) -> u32 {
    var h = 0x9E3779B9u;
    for (var w = 0u; w < key_words(mode); w += 1u) {
        var k = key_word(mode, i, w) * 0xCC9E2D51u;
        k = (k << 15u) | (k >> 17u);
        h = h ^ (k * 0x1B873593u);
        h = (h << 13u) | (h >> 19u);
        h = h * 5u + 0xE6546B64u;
    }
    h = h ^ (h >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    return h ^ (h >> 16u);
}

// The slot of sample i's key; a slot holds the lowest sample + 1 of its key
// once every sample is inserted (any member's key is the group's key). The
// table is at most half full, so probing never wraps around; a bounded
// probe count flags a broken table instead of hanging the GPU.
fn insert_key(mode: u32, i: u32) -> u32 {
    let mask = params.counts.y;
    var slot = key_hash(mode, i) & mask;
    for (var probe = 0u; probe < 2u * mask + 64u; probe += 1u) {
        let current = atomicLoad(&table[slot]);
        if current == 0u {
            let result = atomicCompareExchangeWeak(&table[slot], 0u, i + 1u);
            if result.exchanged {
                return slot;
            }
            if result.old_value == 0u {
                continue;
            }
            if same_key(mode, result.old_value - 1u, i) {
                atomicMin(&table[slot], i + 1u);
                return slot;
            }
        } else if same_key(mode, current - 1u, i) {
            atomicMin(&table[slot], i + 1u);
            return slot;
        }
        slot = (slot + 1u) & mask;
    }
    atomicMax(&status[3], 1u);
    return slot;
}

@compute @workgroup_size(256)
fn insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i >= sample_count() {
        return;
    }
    group_slot[i] = insert_key(params.counts.z, i);
}

// ExactBits: samples per position (into a second table) for the CPU's
// sum-of-squared-group-sizes work bound.
@compute @workgroup_size(256)
fn count_positions(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i >= sample_count() {
        return;
    }
    atomicAdd(&position_counts[insert_key(0u, i)], 1u);
}

var<workgroup> wide: array<vec2<u32>, 256>;

@compute @workgroup_size(256)
fn work_reduce(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = thread_index(workgroup_id, workgroups, local);
    var value = vec2<u32>(0u, 0u);
    if slot < arrayLength(&position_counts) {
        let count = atomicLoad(&position_counts[slot]);
        value = mul32(count, count);
    }
    wide[local] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if local < stride {
            wide[local] = u64_add(wide[local], wide[local + stride]);
        }
        workgroupBarrier();
    }
    if local == 0u {
        let total = wide[0];
        if !u64_is_zero(total) {
            let old = atomicAdd(&status[1], total.y);
            let carry = select(0u, 1u, old + total.y < old);
            atomicAdd(&status[2], total.x + carry);
        }
    }
}

// ---------------------------------------------------------------- scans

var<workgroup> scan: array<u32, 256>;

// Inclusive Hillis-Steele scan of one value per thread.
fn workgroup_inclusive_scan(local: u32, value: u32) -> u32 {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset = offset * 2u) {
        var add = 0u;
        if local >= offset {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

@compute @workgroup_size(256)
fn heads(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i >= sample_count() {
        return;
    }
    ranks[i] = select(0u, 1u, atomicLoad(&table[group_slot[i]]) == i + 1u);
}

// Sum of each 1024-entry chunk of scan_data.
@compute @workgroup_size(256)
fn scan_reduce(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let chunk = block_index(workgroup_id, workgroups);
    let length = arrayLength(&scan_data);
    var sum = 0u;
    for (var k = 0u; k < 4u; k += 1u) {
        let at = chunk * BLOCK + local * 4u + k;
        if at < length {
            sum += scan_data[at];
        }
    }
    let total = workgroup_inclusive_scan(local, sum);
    if local == 255u && chunk + 1u < arrayLength(&scan_sums) {
        scan_sums[chunk] = total;
    }
}

// One workgroup: exclusive scan of the chunk sums, the total at the end.
@compute @workgroup_size(256)
fn scan_chunks(@builtin(local_invocation_index) local: u32) {
    let chunks = arrayLength(&scan_sums) - 1u;
    let per_thread = (chunks + 255u) / 256u;
    let first = local * per_thread;
    var sum = 0u;
    for (var i = first; i < min(first + per_thread, chunks); i += 1u) {
        sum += scan_sums[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < min(first + per_thread, chunks); i += 1u) {
        let value = scan_sums[i];
        scan_sums[i] = running;
        running += value;
    }
    if local == 255u {
        scan_sums[chunks] = inclusive;
    }
}

// In-place exclusive scan of each chunk plus its chunk prefix.
@compute @workgroup_size(256)
fn scan_apply(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let chunk = block_index(workgroup_id, workgroups);
    let length = arrayLength(&scan_data);
    var values = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let at = chunk * BLOCK + local * 4u + k;
        if at < length {
            values[k] = scan_data[at];
        }
    }
    let sum = values.x + values.y + values.z + values.w;
    var running = workgroup_inclusive_scan(local, sum) - sum;
    if chunk + 1u < arrayLength(&scan_sums) {
        running += scan_sums[chunk];
    }
    for (var k = 0u; k < 4u; k += 1u) {
        let at = chunk * BLOCK + local * 4u + k;
        if at < length {
            scan_data[at] = running;
        }
        running += values[k];
    }
}

// Output of every sample (its head's rank), and the radix input pairs.
@compute @workgroup_size(256)
fn assign(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i >= sample_count() {
        return;
    }
    let output = ranks[atomicLoad(&table[group_slot[i]]) - 1u];
    source_to_output[i] = output;
    radix_keys_out[i] = output;
    radix_values_out[i] = i;
}

// ---------------------------------------------------------------- radix

var<workgroup> digit_counts: array<atomic<u32>, 256>;

// Digit counts of each 1024-sample block, digit-major (histogram[digit *
// blocks + block]) so one exclusive scan gives stable scatter bases.
@compute @workgroup_size(256)
fn radix_hist(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = block_index(workgroup_id, workgroups);
    let blocks = pass_params.y;
    let shift = pass_params.x;
    atomicStore(&digit_counts[local], 0u);
    workgroupBarrier();
    for (var k = 0u; k < 4u; k += 1u) {
        let i = block * BLOCK + k * 256u + local;
        if block < blocks && i < sample_count() {
            atomicAdd(&digit_counts[(radix_keys_in[i] >> shift) & 255u], 1u);
        }
    }
    workgroupBarrier();
    let count = atomicLoad(&digit_counts[local]);
    if block < blocks {
        scan_data[local * blocks + block] = count;
    }
}

var<workgroup> sort_keys: array<u32, 1024>;
var<workgroup> digit_start: array<u32, 256>;

// Stable scatter: the block is sorted by (digit, position) with a bitonic
// sort, so a sample's rank among its digit is its sorted position minus the
// digit's first sorted position.
@compute @workgroup_size(256)
fn radix_scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = block_index(workgroup_id, workgroups);
    let blocks = pass_params.y;
    let shift = pass_params.x;
    for (var k = 0u; k < 4u; k += 1u) {
        let p = k * 256u + local;
        let i = block * BLOCK + p;
        var digit = 256u;
        if block < blocks && i < sample_count() {
            digit = (radix_keys_in[i] >> shift) & 255u;
        }
        sort_keys[p] = (digit << 10u) | p;
    }
    workgroupBarrier();
    for (var size = 2u; size <= BLOCK; size = size * 2u) {
        for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
            for (var h = 0u; h < 2u; h += 1u) {
                let t = local + h * 256u;
                let a = 2u * stride * (t / stride) + (t % stride);
                let b = a + stride;
                let ascending = (a & size) == 0u;
                let x = sort_keys[a];
                let y = sort_keys[b];
                if (x > y) == ascending {
                    sort_keys[a] = y;
                    sort_keys[b] = x;
                }
            }
            workgroupBarrier();
        }
    }
    for (var k = 0u; k < 4u; k += 1u) {
        let p = k * 256u + local;
        let digit = sort_keys[p] >> 10u;
        if digit < 256u && (p == 0u || (sort_keys[p - 1u] >> 10u) != digit) {
            digit_start[digit] = p;
        }
    }
    workgroupBarrier();
    for (var k = 0u; k < 4u; k += 1u) {
        let p = k * 256u + local;
        let entry = sort_keys[p];
        let digit = entry >> 10u;
        if digit < 256u {
            let source = block * BLOCK + (entry & 1023u);
            let destination = histogram[digit * blocks + block] + p - digit_start[digit];
            radix_keys_out[destination] = radix_keys_in[source];
            radix_values_out[destination] = radix_values_in[source];
        }
    }
}

// ---------------------------------------------------------------- outputs

fn output_count() -> u32 {
    return head_sums[arrayLength(&head_sums) - 1u];
}

// Row starts from the output-sorted keys (radix_keys_in = final keys).
@compute @workgroup_size(256)
fn row_offsets(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let p = thread_index(workgroup_id, workgroups, local);
    let n = sample_count();
    if p >= n {
        return;
    }
    let output = radix_keys_in[p];
    if p == 0u || radix_keys_in[p - 1u] != output {
        offsets[output] = p;
    }
    if p + 1u == n {
        offsets[output + 1u] = n;
    }
}

fn copy_point(output: u32, source: u32) {
    for (var axis = 0u; axis < 3u; axis += 1u) {
        out_points[output * 3u + axis] = points[source * 3u + axis];
    }
}

// One compensated step (CPU `CompensatedSum::add`); a single code path, as
// FXC inlines every call site.
fn neumaier_add(state: vec4<u32>, value: vec2<u32>) -> vec4<u32> {
    let sum = state.xy;
    let combined = f64_add(sum, value);
    let sum_larger = !u64_lt(f64_magnitude(sum), f64_magnitude(value));
    let larger = select(value, sum, sum_larger);
    let smaller = select(sum, value, sum_larger);
    let error = f64_add(f64_sub(larger, combined), smaller);
    return vec4<u32>(combined, f64_add(state.zw, error));
}

@compute @workgroup_size(64)
fn represent_voxels(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let output = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if output >= output_count() {
        return;
    }
    let start = offsets[output];
    let end = offsets[output + 1u];
    let first = sources[start];
    for (var w = 0u; w < 6u; w += 1u) {
        out_cells[output * 6u + w] = keys[first * 6u + w];
    }
    let policy = params.counts.w;
    // Long voxels (listed by `long_voxel_list`) are finished on the host.
    if policy == 1u || end - start > LONG_VOXEL {
        copy_point(output, first);
        out_representatives[output] = first;
        return;
    }
    // Sequential compensated f64 sums in ascending source order.
    var sums = array<vec4<u32>, 3>(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
    for (var k = start; k < end; k += 1u) {
        let s = sources[k];
        for (var axis = 0u; axis < 3u; axis += 1u) {
            sums[axis] = neumaier_add(sums[axis], f64_from_f32_bits(points[s * 3u + axis]));
        }
    }
    let count = f64_from_u32(end - start);
    var centroid: array<vec2<u32>, 3>;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        centroid[axis] = f64_div(f64_add(sums[axis].xy, sums[axis].zw), count);
    }
    if policy == 0u {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            out_points[output * 3u + axis] = f32_bits_from_f64(centroid[axis]);
        }
        out_representatives[output] = 0xFFFFFFFFu;
        return;
    }
    // Nearest to the f64 centroid, |d|^2 = (x*x + y*y) + z*z; ties keep the
    // lower source.
    var best = first;
    var best_distance = vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu);
    for (var k = start; k < end; k += 1u) {
        let s = sources[k];
        var distance = vec2<u32>(0u, 0u);
        for (var axis = 0u; axis < 3u; axis += 1u) {
            let d = f64_sub(f64_from_f32_bits(points[s * 3u + axis]), centroid[axis]);
            distance = f64_add(distance, f64_mul(d, d));
        }
        if u64_lt(distance, best_distance) {
            best = s;
            best_distance = distance;
        }
    }
    copy_point(output, best);
    out_representatives[output] = best;
}

// Lists the voxels the host finishes (more than LONG_VOXEL members).
@compute @workgroup_size(256)
fn long_voxel_list(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let output = thread_index(workgroup_id, workgroups, local);
    if output >= output_count() {
        return;
    }
    let start = offsets[output];
    let end = offsets[output + 1u];
    if end - start > LONG_VOXEL {
        let at = atomicAdd(&status[1], 1u);
        if at * 3u + 2u < arrayLength(&long_voxels) {
            long_voxels[at * 3u] = output;
            long_voxels[at * 3u + 1u] = start;
            long_voxels[at * 3u + 2u] = end;
        }
    }
}

@compute @workgroup_size(256)
fn represent_duplicates(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let output = thread_index(workgroup_id, workgroups, local);
    if output >= output_count() {
        return;
    }
    let first = sources[offsets[output]];
    copy_point(output, first);
    if params.extra.y == 1u {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            out_normals[output * 3u + axis] = normals[first * 3u + axis];
        }
    }
}

// Compact download of the source map: heads (lowest source of an output)
// are implied by their order, so only non-heads carry an output index, at
// position sample - (heads before it).
@compute @workgroup_size(256)
fn pack_download(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let word = thread_index(workgroup_id, workgroups, local);
    let n = sample_count();
    let words = (n + 31u) / 32u;
    if word >= words {
        return;
    }
    var bits = 0u;
    for (var b = 0u; b < 32u; b += 1u) {
        let i = word * 32u + b;
        if i < n {
            if atomicLoad(&table[group_slot[i]]) == i + 1u {
                bits = bits | (1u << b);
            } else {
                packed[words + i - ranks[i]] = source_to_output[i];
            }
        }
    }
    packed[word] = bits;
}

// Bits per sample of the remap download: enough for every output index
// (`remap_bits` on the host).
fn remap_bits() -> u32 {
    return 32u - countLeadingZeros(max(sample_count() - 1u, 1u));
}

// The source map at remap_bits() bits per sample, little-endian bit order:
// each invocation assembles one packed word from the samples
// overlapping it (at most 32). The host keeps sample_count() * remap_bits()
// a word below the u32 range.
@compute @workgroup_size(256)
fn pack_remap(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let word = thread_index(workgroup_id, workgroups, local);
    let n = sample_count();
    let bits = remap_bits();
    let total = n * bits;
    if word >= (total + 31u) / 32u {
        return;
    }
    let first = word * 32u;
    var value = 0u;
    var sample = first / bits;
    loop {
        if sample >= n {
            break;
        }
        let start = sample * bits;
        if start >= first + 32u {
            break;
        }
        let output = source_to_output[sample];
        if start >= first {
            value = value | (output << (start - first));
        } else {
            value = value | (output >> (first - start));
        }
        sample += 1u;
    }
    packed[word] = value;
}

// Rows start with their head, so a row position holding a non-head source
// is preceded by (its output + 1) heads.
@compute @workgroup_size(256)
fn pack_rows(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let p = thread_index(workgroup_id, workgroups, local);
    let n = sample_count();
    if p >= n {
        return;
    }
    let source = sources[p];
    if atomicLoad(&table[group_slot[source]]) != source + 1u {
        let base = (n + 31u) / 32u + n - output_count();
        packed[base + p - source_to_output[source] - 1u] = source;
    }
}
