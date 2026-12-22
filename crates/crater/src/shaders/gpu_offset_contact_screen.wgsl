// Large contact-report route. Each invocation visits one left face in one disjoint target BVH.
@group(0) @binding(7) var<storage,read_write> pending:array<vec2<u32>>;
@compute @workgroup_size(64)
fn classify_contacts(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x+params._c;if i>=params.nt{return;}
    let a=faces[i].xyz;let a0=vertex(a.x);let a1=vertex(a.y);let a2=vertex(a.z);
    let lo=min(a0,min(a1,a2));let hi=max(a0,max(a1,a2));
    // M bounds every rounded edge component. For normal finite inputs with M >= 2^-25,
// the six rounded differences, two products and subtraction for one cross component
// have absolute error below 1e-6 M^2 (unit roundoff 2^-24). The longest true edge
// has squared norm at most 3 (1+2^-23)^2 M^2. A component above 5e-6 M^2
// therefore implies the CPU squared-normal test is strictly positive.
    let e=a1-a0;let f=a2-a0;let hi_edge=max(abs(e),max(abs(f),abs(a2-a1)));
    let m=max(hi_edge.x,max(hi_edge.y,hi_edge.z));let c=abs(cross(e,f));
    if m<0x1p-25f || max(c.x,max(c.y,c.z))<=0.000005*m*m {atomicOr(&report[3],2u);}
    var pairs=0u;var adj=0u;var n=0u;
    // The input hierarchy includes 1/16 padding. Only this distance plus a
    // rounding margin is needed. Each bounded coordinate and bound rounds
    // by at most 2^-22; 2^-17 covers their sum and the normal multiplication.
    let distance = abs(bitcast<f32>(f32_bits_from_f64(params.dist)));
    let shrink = 0.0625f - (distance + 0x1p-17f);
    let prune_low = lo + vec3<f32>(shrink);
    let prune_high = hi - vec3<f32>(shrink);
    while n<arrayLength(&nodes) {
        let node=nodes[n];
        if any(prune_low>node.hi) || any(prune_high<node.lo){n=node.end;continue;}
        n+=1u;if node.leaf==0xffffffffu || node.leaf<=i{continue;}
        let b=faces[node.leaf].xyz;let b0=vertex(b.x);let b1=vertex(b.y);let b2=vertex(b.z);
        if any(lo>max(b0,max(b1,b2))) || any(hi<min(b0,min(b1,b2))){continue;}
        pairs+=1u;
        adj+=u32(any(b==vec3<u32>(a.x))||any(b==vec3<u32>(a.y))||any(b==vec3<u32>(a.z)));
        if !certified_no_contact(a0,a1,a2,b0,b1,b2) {
            let left = array<vec3<f32>, 3>(a0, a1, a2);
            let right = array<vec3<f32>, 3>(b0, b1, b2);
            if !projected_separator(left, right) && !projected_separator(right, left) {
                let slot=atomicAdd(&report[4],1u);
                if slot<arrayLength(&pending){pending[slot]=vec2<u32>(i,node.leaf);}else{atomicOr(&report[3],16u);}
            }
        }
    }
    let prev=atomicAdd(&report[1],pairs);if prev>0xffffffffu-pairs {atomicOr(&report[3],32u);}
    let oldadj=atomicAdd(&report[2],adj);if oldadj>0xffffffffu-adj {atomicOr(&report[3],32u);}
}
@compute @workgroup_size(64)
fn summarize_volume_2d(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let ordinal=group.x+32768u*group.y; if ordinal>=BINS*((params.nt+63u)/64u){return;}
    let block=ordinal/BINS;
    let candidate=ordinal%BINS;
    let nblocks=(params.nt+BLOCK_SIZE-1u)/BLOCK_SIZE;
    let exponent=predicted_bin(block,nblocks)+i32(candidate)-2;
    let index=block*BLOCK_SIZE+lane;
    var d=OffsetDelta(vec2<u32>(0),vec2<u32>(0));
    if index<params.nt {d=delta_in_bin(terms[index],exponent);}
    delta_sums[lane]=d.signed_value;delta_abs[lane]=d.absolute;
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1){
        if lane<stride {
            let right=delta_abs[lane+stride];let left=delta_abs[lane];
            delta_sums[lane]=u64_add(delta_sums[lane],delta_sums[lane+stride]);
            delta_abs[lane]=u64_add(left,right);
            if ((left.x|right.x)&0x80000000u)!=0u {delta_abs[lane]=vec2<u32>(0x80000000u,0u);}
        }
        workgroupBarrier();
    }
    if lane==0u {
        let record=params.nt+ordinal*2u;
        terms[record]=delta_sums[0];terms[record+1u]=delta_abs[0];
    }
}

