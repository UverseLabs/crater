// A source-ordered binary64 sum can be combined exactly within one binade.
// Each term has a unique integer increment in that binade's ULPs unless it
// is exactly at a rounding midpoint. Summaries containing such a term are
// discarded. The sum of absolute increments proves every intermediate stays
// strictly within the binade, including one ULP of extra rounding room.
// Otherwise the fold replays the same binary64 operations in source order.
// The five exponent guesses only choose which summaries are available.
// Words are high first. A high-set magnitude marks an unrepresentable block.
struct OffsetDelta { signed_value:vec2<u32>, absolute:vec2<u32> }
fn delta_in_bin(t:vec2<u32>, exponent:i32)->OffsetDelta {
    let zero=vec2<u32>(0);
    let one=vec2<u32>(0,1);
    let invalid=OffsetDelta(zero,vec2<u32>(0x80000000u,0u));
    if exponent<=0 || exponent>=2047 {return invalid;}
    let te=i32((t.x>>20u)&0x7ffu);
    if te==0 {if (t.x&0x7fffffffu)==0u && t.y==0u {return OffsetDelta(zero,zero);}return invalid;}
    if te>exponent {return invalid;}
    let g=u32(exponent-te);
    if g>53u {return OffsetDelta(zero,zero);}
    let mantissa=vec2<u32>((t.x&0xfffffu)|0x100000u,t.y);
    var delta=u64_shr(mantissa,g);
    if g!=0u {
        let rem=u64_sub(mantissa,u64_shl(delta,g));
        let mid=u64_shl(one,g-1u);
        if all(rem==mid) {return invalid;}
        if u64_lt(mid,rem) {delta=u64_add(delta,one);}
    }
    var signed_delta=delta;
    if (t.x&0x80000000u)!=0u {signed_delta=u64_sub(zero,delta);}
    return OffsetDelta(signed_delta,delta);
}
const BLOCK_SIZE:u32=64u;
const BINS:u32=5u;
fn predicted_bin(block:u32,nblocks:u32)->i32 {
    return i32(params.source_volume_exponent)+i32(firstLeadingBit(max(block,1u)))-i32(firstLeadingBit(nblocks));
}
var<workgroup> delta_sums:array<vec2<u32>,64>;
var<workgroup> delta_abs:array<vec2<u32>,64>;
@compute @workgroup_size(64)
fn summarize_volume(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let block=group.x/BINS;
    let candidate=group.x%BINS;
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
        let record=params.nt+group.x*2u;
        terms[record]=delta_sums[0];terms[record+1u]=delta_abs[0];
    }
}
fn source_order_volume()->vec2<u32>{
    let nblocks=(params.nt+BLOCK_SIZE-1u)/BLOCK_SIZE;
    var sum=vec2<u32>(0);
    for(var block=0u;block<nblocks;block+=1u){
        let e=i32((sum.x>>20u)&0x7ffu);
        let h=e-predicted_bin(block,nblocks)+2;
        var accepted=false;
        if e>0 && e<2047 && h>=0 && h<i32(BINS) {
            let rec=params.nt+2u*(block*BINS+u32(h));
            let abs_total=terms[rec+1u];
            if abs_total.x<0x100000u {
                let m=vec2<u32>((sum.x&0xfffffu)|0x100000u,sum.y);
                let room_low=u64_sub(m,vec2<u32>(0x100000u,0u));
                let room_high=u64_sub(vec2<u32>(0x1fffffu,0xffffffffu),m);
                let guard=u64_add(abs_total,vec2<u32>(0u,1u));
                if u64_lt(guard,room_low) && u64_lt(guard,room_high) {
                    var net=terms[rec];
                    if (sum.x&0x80000000u)!=0u {net=u64_sub(vec2<u32>(0u),net);}
                    let updated=u64_add(m,net);
                    sum=vec2<u32>((sum.x&0xfff00000u)|(updated.x&0xfffffu),updated.y);
                    accepted=true;
                }
            }
        }
        if !accepted {
            for(var i=block*BLOCK_SIZE;i<min((block+1u)*BLOCK_SIZE,params.nt);i+=1u){sum=f64_add_fast(sum,terms[i]);}
        }
    }
    return sum;
}


@compute @workgroup_size(1)
fn volume_from_blocks() {
    store_offset_volume(source_order_volume());
}
