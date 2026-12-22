// Complete transverse closed contours. Mesh incidence is sorted by input
// vertex pair. This is exactly SliceResult's edge-point order. Each triangle
// has one segment. A point emits its segments to larger point IDs, ordered
// by the other point then source triangle. Nonregular cuts request fallback.
@group(0) @binding(12) var<storage,read> edges:array<vec4<u32>>;
@group(0) @binding(13) var<storage,read> incidents:array<vec4<u32>>;
// Per crossing edge: local point & segment prefix; other crossing edge in
// each incident face (same order as the two input incidences).
@group(0) @binding(14) var<storage,read_write> links:array<vec4<u32>>;
@group(0) @binding(15) var<storage,read_write> edge_groups:array<vec2<u32>>;
@group(0) @binding(16) var<storage,read_write> graph_meta:array<atomic<u32>>;
struct Point { source:vec2<u32>, x:vec2<u32>, y:vec2<u32>, z:vec2<u32> }
@group(0) @binding(17) var<storage,read_write> points:array<Point>;
@group(0) @binding(18) var<storage,read_write> segments:array<vec4<u32>>;
struct Neighbors { first:atomic<u32>, last:atomic<u32> }
@group(0) @binding(19) var<storage,read_write> neighbors:array<Neighbors>;
@group(0) @binding(20) var<storage,read_write> visited:array<u32>;
@group(0) @binding(21) var<storage,read_write> trail:array<vec2<u32>>;
@group(0) @binding(22) var<storage,read_write> paths:array<vec2<u32>>;
@compute @workgroup_size(128)
fn graph_diagnostics(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let t=128u*group_index(w,nw.x)+l;var counts=vec2<u32>(0u);
    if t<arrayLength(&triangles){
        let tri=triangles[t];let q=vec3<u32>(distances[tri.x].sign,distances[tri.y].sign,distances[tri.z].sign);
        if any(q==vec3<u32>(2u)){atomicOr(&graph_meta[0],1u);}
        if all(q==vec3<u32>(0u)){counts.x=1u;}else if all(q==vec3<u32>(1u)){counts.y=1u;}
    }
    prefix[l]=counts;
    for(var width=64u;width>0u;width/=2u){workgroupBarrier();if l<width{prefix[l]+=prefix[l+width];}}
    if l==0u {atomicAdd(&graph_meta[1],prefix[0].x);atomicAdd(&graph_meta[2],prefix[0].y);}
}
fn other_crossing(edge:u32,t:u32)->u32{
    let tri=triangles[t];let ids=edge_ids[t];
    for(var j=0u;j<3u;j++){
        let u=distances[tri[j]].sign;let v=distances[tri[(j+1u)%3u]].sign;
        if ids[j]!=edge && u<2u && v<2u && u!=v{return ids[j];}
    }
    return NONE;
}
@compute @workgroup_size(128)
fn graph_offsets(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let g=group_index(w,nw.x);let e=128u*g+l;var own=vec2<u32>(0u);var other=vec2<u32>(NONE);
    if e<arrayLength(&edges){
        let edge=edges[e];let a=distances[edge.x].sign;let b=distances[edge.y].sign;
        if a<2u && b<2u && a!=b{
            if edge.w!=2u{atomicOr(&graph_meta[0],2u);}
            else{
                other=vec2<u32>(other_crossing(e,incidents[edge.z].x),other_crossing(e,incidents[edge.z+1u].x));
                if any(other==vec2<u32>(NONE)){atomicOr(&graph_meta[0],4u);}
                else{own=vec2<u32>(1u,u32(other.x>e)+u32(other.y>e));}
            }
        }
    }
    prefix[l]=own;
    for(var step=1u;step<128u;step*=2u){
        workgroupBarrier();var prior=vec2<u32>(0u);
        if l>=step{prior=prefix[l-step];}workgroupBarrier();prefix[l]+=prior;
    }
    if e<arrayLength(&edges){links[e]=vec4<u32>(prefix[l]-own,other);}
    if l==127u && g+1u<arrayLength(&edge_groups){edge_groups[g]=prefix[l];}
}
@compute @workgroup_size(1)
fn graph_scan(){
    let n=arrayLength(&edge_groups)-1u;var sum=vec2<u32>(0u);
    for(var g=0u;g<n;g++){let local=edge_groups[g];edge_groups[g]=sum;sum+=local;}
    edge_groups[n]=sum;
    let crossings=arrayLength(&triangles)-atomicLoad(&graph_meta[1])-atomicLoad(&graph_meta[2]);
    atomicStore(&graph_meta[3],crossings);atomicStore(&graph_meta[4],sum.x);atomicStore(&graph_meta[5],sum.y);
    if sum.x!=sum.y || sum.y!=crossings || sum.x>arrayLength(&points){atomicOr(&graph_meta[0],8u);}
}
fn point_rank(edge:u32)->u32{return edge_groups[edge/128u].x+links[edge].x;}
fn lerp_word(a:u32,b:u32,t:vec2<u32>)->vec2<u32>{
    let x=f64_from_f32_bits(a);return f64_add(x,f64_mul(f64_sub(f64_from_f32_bits(b),x),t));
}
@compute @workgroup_size(128)
fn graph_points(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let e=128u*group_index(w,nw.x)+l;if e>=arrayLength(&edges) || atomicLoad(&graph_meta[0])!=0u{return;}
    let link=links[e];if link.z==NONE{return;}
    let edge=edges[e];let a=incidents[edge.z];let b=incidents[edge.z+1u];
    let chosen=select(a,b,link.w<link.z || (link.w==link.z && b.x<a.x));
    let forward=chosen.z==1u;
    let lo=positions[edge.x];let hi=positions[edge.y];
    let d0=f64_magnitude(distances[edge.x].value);let d1=f64_magnitude(distances[edge.y].value);
    let scale=select(d0,d1,u64_lt(d0,d1));
    let left=f64_div(d0,scale);let right=f64_div(d1,scale);let total=f64_add(left,right);
    var t=f64_div(select(right,left,forward),total);if !forward {t=f64_sub(vec2<u32>(0x3ff00000u,0u),t);}
    points[point_rank(e)]=Point(edge.xy,lerp_word(lo.x,hi.x,t),lerp_word(lo.y,hi.y,t),lerp_word(lo.z,hi.z,t));
}
@compute @workgroup_size(128)
fn graph_segments(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let e=128u*group_index(w,nw.x)+l;if e>=arrayLength(&edges) || atomicLoad(&graph_meta[0])!=0u{return;}
    let link=links[e];if link.z==NONE{return;}
    var other=link.zw;let loc=edges[e].z;var ids=vec2<u32>(incidents[loc].x,incidents[loc+1u].x);
    if other.y<other.x || (other.y==other.x && ids.y<ids.x){other=other.yx;ids=ids.yx;}
    let p=point_rank(e);var next=edge_groups[e/128u].y+link.y;
    for(var j=0u;j<2u;j++){if other[j]>e {segments[next]=vec4<u32>(p,point_rank(other[j]),ids[j],0u);next++;}}
}
@compute @workgroup_size(128)
fn graph_neighbors(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let i=128u*group_index(w,nw.x)+l;
    if atomicLoad(&graph_meta[0])!=0u || i>=atomicLoad(&graph_meta[5]){return;}
    let seg=segments[i];
    for(var j=0u;j<2u;j++){atomicMax(&neighbors[seg[j]].first,~i);atomicMax(&neighbors[seg[j]].last,i);}
}
@compute @workgroup_size(1)
fn graph_trails(){
    if atomicLoad(&graph_meta[0])!=0u{return;}
    let n=atomicLoad(&graph_meta[5]);var start=0u;var cursor=0u;var loops=0u;
    // The smallest segment begins at the smallest point of its component.
    // Ascending unvisited starts therefore reproduce CPU lexicographic order.
    for(var i=0u;i<n;i++){
        if visited[i]!=0u{continue;}
        start=cursor;let origin=segments[i].x;var p=origin;var seg=i;
        loop{
            if seg>=n || visited[seg]!=0u || cursor>=arrayLength(&trail){atomicOr(&graph_meta[0],16u);return;}
            visited[seg]=1u;trail[cursor]=vec2<u32>(p,seg);cursor++;
            let ends=segments[seg].xy;p=select(ends.x,ends.y,p==ends.x);
            if p==origin{break;}
            let u=~atomicLoad(&neighbors[p].first);let v=atomicLoad(&neighbors[p].last);
            seg=select(u,v,u==seg);
        }
        trail[cursor]=vec2<u32>(origin,NONE);cursor++;
        paths[loops]=vec2<u32>(start,cursor-start);loops++;
    }
    atomicStore(&graph_meta[6],loops);atomicStore(&graph_meta[7],cursor);
}
