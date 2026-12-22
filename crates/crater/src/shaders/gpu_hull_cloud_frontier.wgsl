
// In this envelope the historical integer fallback always fits in 256 bits.
// Zero is allowed. Every other exponent lies within 52 of every other one.
fn bounded(p:vec3<u32>)->bool {
    let x=p&vec3<u32>(0x7fffffffu);
    return all((x==vec3<u32>(0u))|((x>=vec3<u32>(0x2d800000u))&(x<=vec3<u32>(0x47800000u))));
}

fn rotated_side(a:vec3<u32>,b:vec3<u32>,c:vec3<u32>,q:vec3<u32>)->i32 {
    if bounded(a)&&bounded(b)&&bounded(c)&&bounded(q) {
        let v=shewchuk_value(bitcast<vec3<f32>>(q),bitcast<vec3<f32>>(b),bitcast<vec3<f32>>(c),bitcast<vec3<f32>>(a));
        if v.x>v.y {return 1;}if v.x< -v.y {return -1;}
    }
    return orient3(a,b,c,q);
}
struct Bounds {lo:vec4<u32>,hi:vec4<u32>}
struct Params {start:u32,end:u32,leaves:u32,count:u32}
@group(0) @binding(0) var<storage,read> positions:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read> tasks:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> boxes:array<Bounds>;
@group(0) @binding(3) var<storage,read> source_ids:array<u32>;
@group(0) @binding(4) var<storage,read_write> rings:array<u32>;
@group(0) @binding(5) var<uniform> params:Params;
fn coord(i:u32)->vec3<f32> {return bitcast<vec3<f32>>(positions[i].xyz);}
fn less(i:u32,j:u32)->bool {
    let a=coord(i);let b=coord(j);
    if a.x!=b.x {return a.x<b.x;}
    if a.y!=b.y {return a.y<b.y;}
    if a.z!=b.z {return a.z<b.z;}
    return i<j;
}
fn bound_score(i:u32,d:vec3<f32>)->f32 {
    let bounds=boxes[i];
    if bitcast<f32>(bounds.lo.x)>bitcast<f32>(bounds.hi.x) {return -3.402823e38;}
    return dot(d,bitcast<vec3<f32>>(select(bounds.lo.xyz,bounds.hi.xyz,d>=vec3<f32>(0.0))));
}
// Inexact scores only nominate a pivot. A certified turn validates it.
fn extreme(d:vec3<f32>,initial:u32)->u32 {
    var winner=initial;var best=dot(d,coord(initial));
    var stack:array<u32,32>;var top=1u;stack[0]=1u;
    while top!=0u {
        top--;let node=stack[top];
        if bound_score(node,d)<=best {continue;}
        if node<params.leaves {
            let left=2u*node;let right=left+1u;
            let first_left=bound_score(left,d)>bound_score(right,d);
            stack[top]=select(left,right,first_left);
            stack[top+1u]=select(right,left,first_left);top+=2u;
        }else {
            let first=(node-params.leaves)*16u;
            let end=min(first+16u,params.count);
            for(var j=first;j<end;j++) {
                let id=source_ids[j];let value=dot(d,coord(id));
                if value>best {best=value;winner=id;}
            }
        }
    }
    return winner;
}
fn corner_signs(a:vec3<u32>,b:vec3<u32>,c:vec3<u32>)->vec3<i32> {
    return vec3<i32>(turn(a,b,c,0u),turn(a,b,c,1u),turn(a,b,c,2u));
}
fn farther(o:u32,prior:u32,proposal:u32,axis:u32)->bool {
    let a=coord(o);let b=coord(prior);let c=coord(proposal);
    let first=(axis+1u)%3u;
    let k=select((axis+2u)%3u,first,a[first]!=b[first]);
    return select(c[k]<b[k],c[k]>b[k],b[k]>a[k]);
}
@compute @workgroup_size(32)
fn walk(@builtin(global_invocation_id) id:vec3<u32>) {
    let q=params.start+id.x;
    if q>=params.end {return;}
    let output=32u*q;
    exact_zero=params.count>>31u;
    let t=tasks[q].xyz;
    let a=positions[t.x].xyz;let b=positions[t.y].xyz;
    var next=t.z;
    var members:array<u32,32>;
    for (var step=0u;step<128u;step++) {
        let c=positions[next].xyz;
        let d=cross(bitcast<vec3<f32>>(b)-bitcast<vec3<f32>>(a),bitcast<vec3<f32>>(c)-bitcast<vec3<f32>>(a));
        let nominee=extreme(d,next);
        if nominee!=next && nominee!=t.x && nominee!=t.y {
            let side=rotated_side(a,b,c,positions[nominee].xyz);
            if side==1 {next=nominee;continue;}
        }
        let signs=corner_signs(a,b,c);
        if any(signs==vec3<i32>(UNSUPPORTED)) || all(signs==vec3<i32>(0)) {rings[output]=0x80000001u;return;}
        var node=1u;var count=0u;var pivot=false;var unresolved=false;
        loop {
            let bounds=boxes[node];
            if bitcast<f32>(bounds.lo.x)<=bitcast<f32>(bounds.hi.x) {
                let corner=select(bounds.lo.xyz,bounds.hi.xyz,signs>vec3<i32>(0));
                let side=rotated_side(a,b,c,corner);
                if side>=0 {
                    if node<params.leaves {node*=2u;continue;}
                    let first=(node-params.leaves)*16u;let end=min(first+16u,params.count);
                    for(var j=first;j<end;j++) {
                        let i=source_ids[j];
                        var value=0;
                        if i!=t.x && i!=t.y && i!=next {value=rotated_side(a,b,c,positions[i].xyz);}
                        if value==UNSUPPORTED {unresolved=true;}
                        else if value>0 {next=i;pivot=true;break;}
                        else if value==0 {if count<32u {members[count]=i;}count++;}
                    }
                    if pivot {break;}
                }
            }
            while node>1u && (node&1u)!=0u {node/=2u;}
            if node==1u {break;}
            node++;
        }
        if pivot {continue;}
        if unresolved || count<3u || count>32u {rings[output]=0x80000002u;return;}
        if count==3u {
            var tri=array<u32,3>(t.x,t.y,next);
            var k=0u;if less(tri[1],tri[k]) {k=1u;}if less(tri[2],tri[k]) {k=2u;}
            rings[output]=3u;
            for(var j=0u;j<3u;j++){rings[output+1u+j]=tri[(k+j)%3u];}
            return;
        }
        let magnitudes=abs(d);
        var axis=0u;
        if magnitudes.y>magnitudes[axis] {axis=1u;}
        if magnitudes.z>magnitudes[axis] {axis=2u;}
        if signs[axis]==0 {
            if signs.x!=0 {axis=0u;}else if signs.y!=0 {axis=1u;}else {axis=2u;}
        }
        var first=members[0];for(var j=1u;j<count;j++){if less(members[j],first){first=members[j];}}
        var p=first;
        for(var depth=0u;depth<31u;depth++) {
            rings[output+1u+depth]=p;
            var best=select(members[0],members[1],members[0]==p);
            for(var j=0u;j<count;j++) {
                let trial=members[j];if trial==p || trial==best {continue;}
                let v=turn(positions[p].xyz,positions[best].xyz,positions[trial].xyz,axis);
                if v==UNSUPPORTED {rings[output]=0x80000003u;return;}
                if v*signs[axis]<0 || (v==0 && farther(p,best,trial,axis)) {best=trial;}
            }
            p=best;
            if p==first {rings[output]=depth+1u;return;}
        }
        rings[output]=0x80000004u;return;
    }
    rings[output]=0x80000005u;
}
