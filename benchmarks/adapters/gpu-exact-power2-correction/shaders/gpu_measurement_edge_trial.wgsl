// Separate SOURCE-ONLY edge-geometry trial. Ordinary f32, NOT emulated f64.
// No TwoSum, low components, FMA residual recovery, or serial partial accumulator.
struct Parameters {
    counts: vec4<u32>, // input count, mode bits(area=1/volume=2), final-stage flag, output count
    scales: vec4<f32>, // exact coordinate multipliers, normalized absolute area/volume budgets
    budgets: vec4<f32>, // relative budget, reduction screening coefficient, geometry coefficient, tiny-term floor
}
struct Record {
    values: vec4<f32>, // area, six-volume (final record: volume), area operation mass, six-volume operation mass
    absolute: vec4<f32>, // absolute area terms, absolute six-volume terms, reserved zero, reserved zero
    status: vec4<u32>, // OR flags, reserved zero words
}
@group(0) @binding(0) var<storage,read> positions:array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var<storage, read> source_records: array<Record>;
@group(0) @binding(4) var<storage, read_write> destination_records: array<Record>;
var<workgroup> reduction_scratch: array<Record,128>;

// Refusal: 1 nonfinite, 2 invalid index, 4 subnormal/FTZ-risk arithmetic,
// 8 conditioning screen exceeds fixed budget. Screening is NOT a universal proof.
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn subnormal(x: f32) -> bool {
    let bits = bitcast<u32>(x) & 0x7fffffffu;
    return bits != 0u && (bits & 0x7f800000u) == 0u;
}
fn scalar_flags(x: f32) -> u32 {
    var flags = 0u;
    if (nonfinite(x)) { flags |= 1u; }
    if (subnormal(x)) { flags |= 4u; }
    return flags;
}
fn vector_flags(x: vec3<f32>) -> u32 {
    return scalar_flags(x.x) | scalar_flags(x.y) | scalar_flags(x.z);
}
struct Product { value: f32, flags: u32 }
fn checked_product(a: f32,b: f32) -> Product {
    let value = a*b;
    var flags = scalar_flags(value);
    // Detect flushed-to-zero or exposed subnormal products before using them.
    if (a != 0.0 && b != 0.0 && value == 0.0) { flags |= 4u; }
    return Product(value,flags);
}
fn checked_difference(a: f32,b: f32) -> Product {
    let value=a-b;
    var flags=scalar_flags(value);
    if (a!=b && value==0.0) { flags |= 4u; }
    return Product(value,flags);
}
fn empty() -> Record { return Record(vec4<f32>(0.0),vec4<f32>(0.0),vec4<u32>(0u)); }
fn merge(a: Record,b: Record) -> Record {
    // Each node is one ordinary addition of two records. Real barriers and
    // distinct storage buffers separate tree levels/stages; no compensation claim.
    var out = Record(a.values+b.values,a.absolute+b.absolute,
        vec4<u32>(a.status.x|b.status.x,0u,0u,0u));
    for (var i=0u;i<4u;i+=1u) { out.status.x |= scalar_flags(out.values[i]) | scalar_flags(out.absolute[i]); }
    return out;
}
fn geometry(index: u32) -> Record {
    var out = empty();
    var face = triangles[index].xyz;
    if (any(face >= vec3<u32>(arrayLength(&positions)))) { out.status.x=2u; return out; }
    // Canonical CYCLIC rotation retains winding and makes base selection stable.
    if (!(face.x <= face.y && face.x <= face.z)) {
        if (face.y <= face.z) { face=face.yzx; } else { face=face.zxy; }
    }
    let scale_spec=exact_power2_spec(bitcast<u32>(parameters.scales.x),bitcast<u32>(parameters.scales.y));
    let a_record=exact_power2_xyz(positions[face.x].xyz,scale_spec);
    let a=bitcast<vec3<f32>>(a_record.xyz_bits);
    let b_record=exact_power2_xyz(positions[face.y].xyz,scale_spec);
    let b=bitcast<vec3<f32>>(b_record.xyz_bits);
    let c_record=exact_power2_xyz(positions[face.z].xyz,scale_spec);
    let c=bitcast<vec3<f32>>(c_record.xyz_bits);
    let e0=checked_difference(b.x,a.x); let e1=checked_difference(b.y,a.y); let e2=checked_difference(b.z,a.z);
    let f0=checked_difference(c.x,a.x); let f1=checked_difference(c.y,a.y); let f2=checked_difference(c.z,a.z);
    let e=vec3<f32>(e0.value,e1.value,e2.value); let f=vec3<f32>(f0.value,f1.value,f2.value);
    out.status.x |= e0.flags|e1.flags|e2.flags|f0.flags|f1.flags|f2.flags;
    out.status.x |= a_record.flags|b_record.flags|c_record.flags|vector_flags(e)|vector_flags(f);
    let p0=checked_product(e.y,f.z); let p1=checked_product(e.z,f.y);
    let p2=checked_product(e.z,f.x); let p3=checked_product(e.x,f.z);
    let p4=checked_product(e.x,f.y); let p5=checked_product(e.y,f.x);
    let k0=checked_difference(p0.value,p1.value); let k1=checked_difference(p2.value,p3.value); let k2=checked_difference(p4.value,p5.value);
    let cross_value=vec3<f32>(k0.value,k1.value,k2.value);
    out.status.x |= k0.flags|k1.flags|k2.flags;
    out.status.x |= p0.flags|p1.flags|p2.flags|p3.flags|p4.flags|p5.flags|vector_flags(cross_value);
    let cross_mass=vec3<f32>(abs(p0.value)+abs(p1.value),abs(p2.value)+abs(p3.value),abs(p4.value)+abs(p5.value));
    if ((parameters.counts.y&1u)!=0u) {
        let k=max(abs(cross_value.x),max(abs(cross_value.y),abs(cross_value.z)));
        if (k>0.0) {
            let normalized=cross_value/k;
            let half=checked_product(0.5,k);
            let area=checked_product(half.value,length(normalized));
            out.values.x=area.value;
            out.status.x |= area.flags|half.flags|vector_flags(normalized);
            if ((cross_value.x!=0.0 && normalized.x==0.0) ||
                (cross_value.y!=0.0 && normalized.y==0.0) ||
                (cross_value.z!=0.0 && normalized.z==0.0)) { out.status.x |= 4u; }
        }
        // Zero crosses are retained as zero area, never deleted using an epsilon.
        let mass=checked_product(0.5,cross_mass.x+cross_mass.y+cross_mass.z);
        out.values.z=mass.value;out.status.x |= mass.flags;
        out.absolute.x=abs(out.values.x);
    }
    if ((parameters.counts.y&2u)!=0u) {
        // a dot ((b-a) cross (c-a)) is the ORIGIN algebraic triple product
        // in real arithmetic, even for open/non-manifold soups. a stays ORIGINAL.
        let v0=checked_product(a.x,cross_value.x); let v1=checked_product(a.y,cross_value.y); let v2=checked_product(a.z,cross_value.z);
        out.values.y=(v0.value+v1.value)+v2.value;
        let m0=checked_product(abs(a.x),cross_mass.x); let m1=checked_product(abs(a.y),cross_mass.y); let m2=checked_product(abs(a.z),cross_mass.z);
        out.values.w=(m0.value+m1.value)+m2.value;
        out.absolute.y=abs(out.values.y);
        out.status.x |= v0.flags|v1.flags|v2.flags|m0.flags|m1.flags|m2.flags|scalar_flags(out.values.y)|scalar_flags(out.values.w);
        // Divide by six ONLY after the complete hierarchy, not for each triangle.
    }
    for (var i=0u;i<4u;i+=1u) { out.status.x |= scalar_flags(out.values[i])|scalar_flags(out.absolute[i]); }
    return out;
}
fn finish_record(record: Record) -> Record {
    var out=record;
    out.values.y=out.values.y/6.0;
    let area_risk=parameters.budgets.z*out.values.z+parameters.budgets.y*out.absolute.x+parameters.budgets.w;
    let volume_risk=(parameters.budgets.z*out.values.w+parameters.budgets.y*out.absolute.y)/6.0+parameters.budgets.w;
    if ((parameters.counts.y&1u)!=0u && area_risk>parameters.scales.z+parameters.budgets.x*abs(out.values.x)) { out.status.x |= 8u; }
    if ((parameters.counts.y&2u)!=0u && volume_risk>parameters.scales.w+parameters.budgets.x*abs(out.values.y)) { out.status.x |= 8u; }
    for (var i=0u;i<4u;i+=1u) { out.status.x |= scalar_flags(out.values[i])|scalar_flags(out.absolute[i]); }
    return out;
}
// Both entry points execute EXACTLY seven bounded pairwise levels in a group.
// A stage reads one input per lane. The host repeats reduce_pass with fresh
// parameters/distinct buffers until output count is one: >=3 stages as required.
@compute @workgroup_size(128)
fn triangle_pass(@builtin(local_invocation_index) lane:u32,
    @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let slot=group.x+group.y*groups.x;
    let index=slot*128u+lane;
    var record=empty();
    if (index<parameters.counts.x) { record=geometry(index); }
    reduction_scratch[lane]=record;
    workgroupBarrier();
    var width=64u;
    loop {
        if (lane<width) { reduction_scratch[lane]=merge(reduction_scratch[lane],reduction_scratch[lane+width]); }
        workgroupBarrier();
        if (width==1u) { break; } width/=2u;
    }
    if (lane==0u && slot<parameters.counts.w) {
        var out=reduction_scratch[0];
        if (parameters.counts.z!=0u) { out=finish_record(out); }
        destination_records[slot]=out;
    }
}
@compute @workgroup_size(128)
fn reduce_pass(@builtin(local_invocation_index) lane:u32,
    @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let slot=group.x+group.y*groups.x;
    let index=slot*128u+lane;
    var record=empty();
    if (index<parameters.counts.x) { record=source_records[index]; }
    reduction_scratch[lane]=record;
    workgroupBarrier();
    var width=64u;
    loop {
        if (lane<width) { reduction_scratch[lane]=merge(reduction_scratch[lane],reduction_scratch[lane+width]); }
        workgroupBarrier();
        if (width==1u) { break; } width/=2u;
    }
    if (lane==0u && slot<parameters.counts.w) {
        var out=reduction_scratch[0];
        if (parameters.counts.z!=0u) { out=finish_record(out); }
        destination_records[slot]=out;
    }
}

