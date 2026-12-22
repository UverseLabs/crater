@group(0) @binding(13) var<uniform> tile:vec4u;
// GPU seeding of `simplify_mesh` (appended to gpu_softf64.wgsl): the summed
// source-plane quadric of every vertex and the initial queue priority of
// every undirected edge, bit-identical to the CPU's f64 evaluation
// (`accumulate_source_quadrics`, `triangle_is_degenerate` and
// `queue_priority` with edge-constrained placement). Every f64 operation is
// one correctly rounded software operation in the CPU's exact evaluation
// order; nothing relies on fused multiply-add or on hardware f64.
//
// The arithmetic is a straight-line register program (assembled on the host
// in gpu_simplify.rs, passed in the uniform block) run by a one-site
// interpreter: each software f64 operation is emitted once, so D3D12's FXC
// compiles the kernels quickly instead of inlining hundreds of operations.
//
// Each vertex sums the quadrics of its incident triangles in ascending
// triangle order (the asset's CSR incidence), exactly the CPU loop's order.
// Finite f32 inputs keep every intermediate finite (|coordinate| < 2^128
// bounds every quadric term far below 2^1023).

struct Params {
    vertex_count: u32,
    edge_count: u32,
    // Threads per dispatch row (2-D dispatch of large meshes).
    row_threads: u32,
    // Program boundaries (instruction indices) and result registers.
    first_end: u32,
    second_end: u32,
    program_end: u32,
    result_a: u32,
    result_b: u32,
    result_c: u32,
    result_d: u32,
    result_e: u32,
    result_f: u32,
    point_c: u32,
    point_e: u32,
    pad0: u32,
    pad1: u32,
    // Four instructions per vec4: op | dst << 8 | a << 16 | b << 24.
    program: array<vec4<u32>, 64>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vertex_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> vertex_triangles: array<u32>;
@group(0) @binding(5) var<storage, read_write> quadrics: array<u32>;

@group(0) @binding(6) var<storage, read_write> edges: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> seeded_quadrics: array<u32>;
@group(0) @binding(8) var<storage, read_write> costs: array<vec2<u32>>;

const OP_ADD: u32 = 0u;
const OP_SUB: u32 = 1u;
const OP_MUL: u32 = 2u;
const OP_DIV: u32 = 3u;
const OP_SQRT: u32 = 4u;
const OP_NEG: u32 = 5u;
const OP_MAX: u32 = 6u;
const OP_CLAMP01: u32 = 7u;
const OP_ROUND32: u32 = 8u;
const OP_MAX0: u32 = 9u;

const REGISTERS: u32 = 96u;
// Fixed registers shared with the host assembler.
const R_ZERO: u32 = 0u;
const R_HALF: u32 = 1u;
const R_ONE: u32 = 2u;
const R_TWO: u32 = 3u;
const R_THREE: u32 = 4u;
const R_FOUR: u32 = 5u;
// Vertex kernel: source points a, b, c; sorted points; accumulators.
const R_PA: u32 = 6u;
const R_SORTED: u32 = 15u;
const R_ACC: u32 = 24u;
// Edge kernel: endpoint quadrics, start and end.
const R_QLOW: u32 = 6u;
const R_QHIGH: u32 = 16u;
const R_START: u32 = 26u;
const R_END: u32 = 29u;

const F64_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const F64_1E_30: vec2<u32> = vec2<u32>(0x39B4484Bu, 0xFEEBC2A0u);
const F64_1E_12: vec2<u32> = vec2<u32>(0x3D719799u, 0x812DEA11u);
// "Not computed": the CPU scores this edge itself. Also marks a coordinate
// whose f32 rounding is not finite (no arithmetic result has this pattern).
const F64_NONE: vec2<u32> = vec2<u32>(0x7FF80000u, 0u);

fn f64_is_neg(a: vec2<u32>) -> bool {
    return (a.x >> 31u) == 1u;
}

// a < b under f64::total_cmp (finite values; -0 < +0).
fn f64_total_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let a_neg = f64_is_neg(a);
    let b_neg = f64_is_neg(b);
    if a_neg != b_neg {
        return a_neg;
    }
    if a_neg {
        return u64_lt(f64_magnitude(b), f64_magnitude(a));
    }
    return u64_lt(a, b);
}

// The correctly rounded f64_sqrt comes from gpu_softf64.wgsl.

// The single site of every software f64 operation. One assignment per case
// and a single return keep FXC's control-flow analysis simple.
fn alu(op: u32, a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var result = a;
    switch op {
        case 0u: {
            result = f64_add(a, b);
        }
        case 1u: {
            result = f64_sub(a, b);
        }
        case 2u: {
            result = f64_mul(a, b);
        }
        case 3u: {
            // Divisors are nonzero wherever the result is used; a discarded
            // degenerate facet may divide by zero.
            if u64_is_zero(f64_magnitude(b)) {
                result = F64_ZERO;
            } else {
                result = f64_div(a, b);
            }
        }
        case 4u: {
            result = f64_sqrt(a);
        }
        case 5u: {
            result = f64_neg(a);
        }
        case 6u: {
            // f64::max of non-negative, non-NaN values.
            if u64_lt(a, b) {
                result = b;
            }
        }
        case 7u: {
            // f64::clamp(0.0, 1.0): -0 stays -0.
            if f64_is_neg(a) && !u64_is_zero(f64_magnitude(a)) {
                result = F64_ZERO;
            } else if !f64_is_neg(a) && u64_lt(vec2<u32>(0x3FF00000u, 0u), a) {
                result = vec2<u32>(0x3FF00000u, 0u);
            }
        }
        case 8u: {
            // `as f32` and back (round_to_mesh_position, one coordinate).
            let bits = f32_bits_from_f64(a);
            if ((bits >> 23u) & 0xFFu) == 0xFFu {
                result = F64_NONE;
            } else {
                result = f64_from_f32_bits(bits);
            }
        }
        default: {
            // f64::max(a, 0.0) of a score sum (never -0, never NaN).
            if f64_is_neg(a) {
                result = F64_ZERO;
            }
        }
    }
    return result;
}

fn instruction(pc: u32) -> u32 {
    return params.program[pc >> 2u][pc & 3u];
}

fn set_constants(r: ptr<function, array<vec2<u32>, REGISTERS>>) {
    (*r)[R_ZERO] = F64_ZERO;
    (*r)[R_HALF] = vec2<u32>(0x3FE00000u, 0u);
    (*r)[R_ONE] = vec2<u32>(0x3FF00000u, 0u);
    (*r)[R_TWO] = vec2<u32>(0x40000000u, 0u);
    (*r)[R_THREE] = vec2<u32>(0x40080000u, 0u);
    (*r)[R_FOUR] = vec2<u32>(0x40100000u, 0u);
}

fn load_position(r: ptr<function, array<vec2<u32>, REGISTERS>>, base: u32, index: u32) {
    let p = positions[index];
    (*r)[base] = f64_from_f32_bits(p.x);
    (*r)[base + 1u] = f64_from_f32_bits(p.y);
    (*r)[base + 2u] = f64_from_f32_bits(p.z);
}

// Lexicographic total_cmp order of points (x, then y, then z).
fn point_total_lt(r: ptr<function, array<vec2<u32>, REGISTERS>>, a: u32, b: u32) -> bool {
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let x = (*r)[a + axis];
        let y = (*r)[b + axis];
        if !u64_eq(x, y) {
            return f64_total_lt(x, y);
        }
    }
    return false;
}

fn swap_points(r: ptr<function, array<vec2<u32>, REGISTERS>>, a: u32, b: u32) {
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let t = (*r)[a + axis];
        (*r)[a + axis] = (*r)[b + axis];
        (*r)[b + axis] = t;
    }
}

@compute @workgroup_size(64)
fn vertex_quadrics(
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let vertex = tile.x + id.x + id.y * params.row_threads;
    if vertex >= params.vertex_count {
        return;
    }
    var r: array<vec2<u32>, REGISTERS>;
    set_constants(&r);
    for (var k = 0u; k < 10u; k += 1u) {
        r[R_ACC + k] = F64_ZERO;
    }
    let begin = vertex_offsets[vertex];
    let end = vertex_offsets[vertex + 1u];
    for (var slot = begin; slot < end; slot += 1u) {
        let triangle = triangles[vertex_triangles[slot]];
        load_position(&r, R_PA, triangle.x);
        load_position(&r, R_PA + 3u, triangle.y);
        load_position(&r, R_PA + 6u, triangle.z);
        for (var k = 0u; k < 9u; k += 1u) {
            r[R_SORTED + k] = r[R_PA + k];
        }
        // Equal points under total_cmp are bitwise identical, so any correct
        // sort yields the CPU's sorted array.
        if point_total_lt(&r, R_SORTED + 3u, R_SORTED) {
            swap_points(&r, R_SORTED, R_SORTED + 3u);
        }
        if point_total_lt(&r, R_SORTED + 6u, R_SORTED + 3u) {
            swap_points(&r, R_SORTED + 3u, R_SORTED + 6u);
        }
        if point_total_lt(&r, R_SORTED + 3u, R_SORTED) {
            swap_points(&r, R_SORTED, R_SORTED + 3u);
        }
        // The program's first part evaluates `triangle_is_degenerate`; the
        // plane quadric is accumulated only for non-degenerate facets.
        var pc = 0u;
        loop {
            if pc >= params.program_end {
                break;
            }
            if pc == params.first_end {
                let longest = r[params.result_a];
                let normalized = r[params.result_b];
                if u64_is_zero(f64_magnitude(longest)) || !u64_lt(F64_1E_12, normalized) {
                    break;
                }
            }
            let word = instruction(pc);
            r[(word >> 8u) & 0xFFu] = alu(word & 0xFFu, r[(word >> 16u) & 0xFFu], r[word >> 24u]);
            pc += 1u;
        }
    }
    for (var k = 0u; k < 10u; k += 1u) {
        quadrics[vertex * 20u + 2u * k] = r[R_ACC + k].x;
        quadrics[vertex * 20u + 2u * k + 1u] = r[R_ACC + k].y;
    }
}

fn is_none(r: ptr<function, array<vec2<u32>, REGISTERS>>, base: u32) -> bool {
    return u64_eq((*r)[base], F64_NONE) || u64_eq((*r)[base + 1u], F64_NONE)
        || u64_eq((*r)[base + 2u], F64_NONE);
}

fn evaluate_edge(edge:vec4<u32>,r:ptr<function,array<vec2<u32>,REGISTERS>>)->vec2<u32>{
 let low=edge.x;let high=edge.y;
    set_constants(r);
    for (var k = 0u; k < 20u; k += 1u) {
        (*r)[R_QLOW + k] = vec2<u32>(
            seeded_quadrics[edge[k / 10u] * 20u + 2u * (k % 10u)],
            seeded_quadrics[edge[k / 10u] * 20u + 2u * (k % 10u) + 1u],
        );
    }
    load_position(r, R_START, low);
    load_position(r, R_END, high);
    // Part one: the summed quadric and the start score; part two: end,
    // midpoint and rounded-midpoint scores and the derivative denominator;
    // part three: the derivative-zero point's score.
    var pc = 0u;
    var third = false;
    loop {
        if pc >= params.program_end {
            break;
        }
        if pc == params.first_end {
            // ZERO_START_SHORTCUT: +0 start score, positive-sign constant.
            if u64_is_zero((*r)[params.result_a]) && !f64_is_neg((*r)[params.result_f]) {
                break;
            }
        }
        if pc == params.second_end {
            if !u64_lt(F64_1E_30, f64_magnitude((*r)[params.result_d])) {
                break;
            }
            third = true;
        }
        let word = instruction(pc);
        (*r)[(word >> 8u) & 0xFFu] = alu(word & 0xFFu, (*r)[(word >> 16u) & 0xFFu], (*r)[word >> 24u]);
        pc += 1u;
    }
 return vec2<u32>(pc,select(0u,1u,third));
}
@compute @workgroup_size(64)
fn edge_costs(
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let edge_index = id.x + id.y * params.row_threads;
    if edge_index >= params.edge_count {
        return;
    }
    let edge = edges[edge_index];
    let low = edge.x;
    let high = edge.y;
    if low == high {
        costs[edge_index] = F64_NONE;
        return;
    }
    var r:array<vec2<u32>,REGISTERS>;let phase=evaluate_edge(edge,&r);let pc=phase.x;let third=phase.y!=0u;
    // Scores are clamped at +0 by the program (never -0), so the total order
    // is the unsigned order of their bits. Start and end round to themselves.
    var best = r[params.result_a];
    if pc > params.first_end {
        if u64_lt(r[params.result_b], best) {
            best = r[params.result_b];
        }
        // Rounded points are choices only when finite.
        if !is_none(&r, params.point_c) && u64_lt(r[params.result_c], best) {
            best = r[params.result_c];
        }
        if third && !is_none(&r, params.point_e) && u64_lt(r[params.result_e], best) {
            best = r[params.result_e];
        }
    }
    costs[edge_index] = best;
}

struct Record { cost:vec2<u32>, parameter:vec2<u32>, placed:vec4<u32> }

@group(0) @binding(9) var<storage,read_write> records:array<Record>;
fn physical_length(r: ptr<function,array<vec2<u32>,REGISTERS>>, which:u32, project:bool) -> vec2<u32> {
 var v=vec2<u32>(0u);
 for(var axis=0u;axis<3u;axis++){
   let dir=f64_sub((*r)[R_END+axis],(*r)[R_START+axis]);
   var delta=dir;
   if project {delta=f64_sub((*r)[which+axis],(*r)[R_START+axis]);}
   let product=f64_mul(delta,dir);
   if axis==0u {v=product;} else {v=f64_add(v,product);}
 }
 return v;
}
fn physical_t(r:ptr<function,array<vec2<u32>,REGISTERS>>,which:u32,len:vec2<u32>)->vec2<u32>{
 if !u64_lt(F64_1E_30,len){return F64_ZERO;}
 let t=f64_div(physical_length(r,which,true),len);
 return alu(OP_CLAMP01,t,t);
}
fn smaller_signed(a:vec2<u32>,b:vec2<u32>)->bool{
 if (a.x>>31u)!=(b.x>>31u){return (a.x>>31u)==1u;}
 if (a.x>>31u)==1u{return u64_lt(b,a);}
 return u64_lt(a,b);
}
fn update_scored_edge(edge_index:u32) {
    if edge_index >= params.edge_count {
        return;
    }
    let edge = edges[edge_index];
    let low = edge.x;
    let high = edge.y;
    if edge.z != 1u {return;}
    edges[edge_index].z=2u;
    if low == high {
        records[edge_index].cost = F64_NONE;
        return;
    }
    var r:array<vec2<u32>,REGISTERS>;let phase=evaluate_edge(edge,&r);let pc=phase.x;let third=phase.y!=0u;
 let len=physical_length(&r,R_START,false);
 var chosen=R_START;var best=r[params.result_a];var best_t=F64_ZERO;
 var t_known=false;
 if pc>params.first_end {
  var sources=array<u32,3>(R_END,params.point_c,params.point_e);
  var scores=array<u32,3>(params.result_b,params.result_c,params.result_e);
  for(var j=0u;j<3u;j++){
   if j==2u && !third {break;}
   let coord=sources[j];if is_none(&r,coord){continue;}
   let cost=r[scores[j]];
   if u64_lt(cost,best){best=cost;chosen=coord;t_known=false;continue;}
   if u64_eq(cost,best){
    if !t_known{best_t=physical_t(&r,chosen,len);t_known=true;}
    let projection=physical_t(&r,coord,len);
    if smaller_signed(projection,best_t){chosen=coord;best_t=projection;}
   }
  }
 }
 var placed=vec4<u32>(0u);
 for(var j=0u;j<3u;j++){placed[j]=f32_bits_from_f64(r[chosen+j]);}
 placed.w = len.x;
 edges[edge_index].w = len.y;
 records[edge_index]=Record(best,physical_t(&r,chosen,len),placed);
}

@group(0) @binding(10) var<storage,read_write> choice:array<u32>;
var<workgroup> candidates:array<u32,64>;
const NO_EDGE:u32=0xffffffffu;
// For every scored edge these two spare words hold the denominator
// already computed for projection. A rejected edge can use its last word
// for the pending chain until it is rescored and re-enters the tournament.
fn exact_edge_length(edge_id: u32) -> vec2<u32> {
    let edge = edges[edge_id];
    if edge.x == edge.y || edge.y >= arrayLength(&positions) { return vec2<u32>(0u); }
    return vec2<u32>(records[edge_id].placed.w, edge.w);
}
fn first_candidate(a:u32,b:u32)->u32{
 if a==NO_EDGE{return b;}if b==NO_EDGE{return a;}
 let ca=records[a];let cb=records[b];
 if any(ca.cost!=cb.cost){return select(b,a,u64_lt(ca.cost,cb.cost));}
 let la=exact_edge_length(a);let lb=exact_edge_length(b);if any(la!=lb){return select(b,a,u64_lt(la,lb));}
 let x=edges[a];let y=edges[b];
 if x.x!=y.x{return select(b,a,x.x<y.x);}
 if x.y!=y.y{return select(b,a,x.y<y.y);}
 return min(a,b);
}
@group(0) @binding(11) var<storage,read_write> sparse_work:array<u32>;
fn score_group(group_index:u32, lane:u32){
 let edge_index=group_index*64u+lane;

 update_scored_edge(edge_index);
 var c=NO_EDGE;
 if edge_index<params.edge_count {let state=edges[edge_index].z;if state==1u||state==2u{c=edge_index;}}
 candidates[lane]=c;
 storageBarrier();workgroupBarrier();
 for(var width=32u;width>0u;width>>=1u){
   if lane<width{candidates[lane]=first_candidate(candidates[lane],candidates[lane+width]);}
   workgroupBarrier();
 }
 if lane==0u{choice[params.vertex_count+group_index]=candidates[0];}
}

@compute @workgroup_size(64)
fn resident_edge_costs(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
 score_group(tile.x/64u+group.x,lane);
}
@compute @workgroup_size(64)
fn score_dirty_groups(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
 let groups=sparse_work[arrayLength(&sparse_work)-18u+6u];
 score_group(sparse_work[groups+group.x],lane);
}
@group(0) @binding(12) var<uniform> tree_pass:vec4u;
fn tree_base(region:u32)->u32 {
    return sparse_work[arrayLength(&sparse_work)-18u+region];
}
// Stable block minima form a 64-way tournament. Only ancestors of modified
// blocks need recalculating. Each level executes in a separate compute pass.
@compute @workgroup_size(64)
fn tournament(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let level=tree_pass.x;
    var node=group.x;
    if tree_pass.y==0u && level<2u {
        node=sparse_work[tree_base(10u+level)+node];
    }
    let child=node*64u+lane;
    var contender=NO_EDGE;
    if child<tree_pass.z {
        if level==0u { contender=choice[params.vertex_count+child]; }
        else { contender=sparse_work[tree_base(11u+level)+child]; }
    }
    candidates[lane]=contender;
    workgroupBarrier();
    for(var width=32u;width>0u;width>>=1u){
        if lane<width {
            candidates[lane]=first_candidate(candidates[lane],candidates[lane+width]);
        }
        workgroupBarrier();
    }
    if lane==0u {sparse_work[tree_base(12u+level)+node]=candidates[0];}
}
