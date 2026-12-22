// One writer processes an entire frontier layer. Each directed edge has one
// owner. Several simultaneous queries can discover the same facet.
struct Entry {a:u32,b:u32,owned:u32,pad:u32}
struct Params {edge_slots:u32,face_slots:u32,queue_slots:u32,point_count:u32}
struct State {faces:u32,directed:u32,next_count:u32,failure:u32,layer_size:u32,passes:u32,reserved0:u32,reserved1:u32}
@group(0) @binding(0) var<uniform> dims:Params;
@group(0) @binding(1) var<storage,read_write> state:State;
@group(0) @binding(2) var<storage,read> completed:array<u32>;
@group(0) @binding(3) var<storage,read_write> edges:array<Entry>;
@group(0) @binding(4) var<storage,read_write> faces:array<u32>;
@group(0) @binding(5) var<storage,read_write> queries:array<vec4<u32>>;
fn slot(a:u32,b:u32)->u32 {
    var hash=(a*0x9e3779b1u)^(b*0x85ebca6bu);
    hash=(hash^(hash>>16u))*0x85ebca6bu;hash^=hash>>13u;
    let mask=dims.edge_slots-1u;
    for(var probe=0u;probe<256u;probe++){
        let ix=(hash+probe)&mask;
        let e=edges[ix];
        if e.a==0u {edges[ix].a=a+1u;edges[ix].b=b;state.reserved0++;return ix;}
        if e.a==a+1u && e.b==b {return ix;}
    }
    return dims.edge_slots;
}
@compute @workgroup_size(1)
fn advance(){
    if state.failure!=0u{return;}
    var count=0u;
    for(var q=0u;q<state.layer_size;q++){
        let start=q*32u;
        let n=completed[start];
        if n<3u || n>31u {state.failure=1u;return;}
        let a=completed[start+1u];let b=completed[start+2u];
        if max(a,b)>=dims.point_count || a==b {state.failure=2u;return;}
        let key=slot(a,b);
        if key==dims.edge_slots {state.failure=3u;return;}
        // Two convex outward facets cannot share the same oriented edge.
        if edges[key].owned!=0u {
            let stored=32u*(edges[key].owned-1u);
            for(var j=0u;j<=n;j++){if faces[stored+j]!=completed[start+j]{state.failure=10u;return;}}
            continue;
        }
        let ordinal=state.faces;
        if ordinal>=dims.face_slots {state.failure=4u;return;}
        for(var i=0u;i<=n;i++){faces[32u*ordinal+i]=completed[start+i];}
        for(var i=0u;i<n;i++){
            let u=completed[start+1u+i];let v=completed[start+1u+(i+1u)%n];
            if max(u,v)>=dims.point_count || u==v {state.failure=5u;return;}
            let f=slot(u,v);if f==dims.edge_slots {state.failure=6u;return;}
            if edges[f].owned!=0u {state.failure=7u;return;}
            edges[f].owned=ordinal+1u;
            let rev=slot(v,u);if rev==dims.edge_slots {state.failure=8u;return;}
            // pad records that a traversal for this orientation exists.
            if edges[rev].owned==0u && edges[rev].pad==0u {
                if count>=dims.queue_slots {state.failure=9u;return;}
                edges[rev].pad=1u;
                queries[count]=vec4<u32>(v,u,completed[start+1u+(i+2u)%n],0u);
                count++;
            }
        }
        state.faces=ordinal+1u;state.directed+=n;
    }
    state.layer_size=count;state.next_count=count;state.passes++;
    if count==0u && (state.directed!=state.reserved0 || state.faces<4u) {state.failure=11u;}
}
