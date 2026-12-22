struct SeedParams { stage: u32, fold: u32, count: u32, groups: u32 }
@group(0) @binding(0) var<storage, read> positions: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> partials: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> seed_params: SeedParams;
const NO_ID: u32 = 0xffffffffu;
var<workgroup> candidates: array<u32, 64>;

fn seed_point(id: u32) -> vec3<u32> {return canonical(positions[id].xyz);}
fn seed_key(bits: u32) -> u32 {
    return select(bits ^ 0x80000000u, ~bits, (bits >> 31u) != 0u);
}
fn compare_lex(u: u32, v: u32) -> u32 {
    let p=seed_point(u); let q=seed_point(v);
    for(var j=0u;j<3u;j++){
        if p[j]!=q[j]{return select(v,u,seed_key(p[j])<seed_key(q[j]));}
    }
    return min(u,v);
}
fn unusable() {atomicOr(&state[5],2u);}
fn eligible(id: u32) -> bool {
    let p=seed_point(id); let stage=seed_params.stage;
    if any((p & vec3<u32>(0x7f800000u)) == vec3<u32>(0x7f800000u)) {
            atomicOr(&state[5],1u);return false;
    }
    // The shared floating filter was qualified on this coordinate envelope.
    if any((p & vec3<u32>(0x7fffffffu)) > vec3<u32>(0x47800000u)) {
        atomicOr(&state[5],128u);return false;
    }
    if stage==0u {return true;}
    let ai=atomicLoad(&state[0]);if ai==NO_ID{return false;}let a=seed_point(ai);
    if stage==1u {return any(p.xy!=a.xy);}
    if stage==2u {
        let ti=atomicLoad(&state[1]);if ti==NO_ID || all(p.xy==a.xy){return false;}
        let s=turn(a,seed_point(ti),p,2u);
        if s==UNSUPPORTED {unusable();return false;}
        return s==0;
    }
    let bi=atomicLoad(&state[2]);if bi==NO_ID{return false;}let b=seed_point(bi);
    if stage==3u {
        if all(a==p)||all(b==p){return false;}
        var unresolved=false;
        for(var j=0u;j<3u;j++){
            let s=turn(a,b,p,(j+2u)%3u);
            if s==UNSUPPORTED{unresolved=true;}else if s!=0{return true;}
        }
        if unresolved{unusable();}return false;
    }
    let ci=atomicLoad(&state[3]);if ci==NO_ID{return false;}
    let s=orient3(a,b,seed_point(ci),p);
    if s==UNSUPPORTED {unusable();return false;}
    return s!=0;
}
fn choose_seed(u: u32,v: u32) -> u32 {
    if u==NO_ID{return v;}if v==NO_ID{return u;}if u==v{return u;}
    let stage=seed_params.stage;
    if stage==0u{return compare_lex(u,v);}
    if stage>=3u{return min(u,v);}
    let a=seed_point(atomicLoad(&state[0]));let p=seed_point(u);let q=seed_point(v);
    var s=0i;
    if stage==1u {s=turn(a,p,q,2u);if s!=UNSUPPORTED{s= -s;}}
    else {
        // XZ has the opposite order of the standard ZX projection.
        if p.x!=a.x {s=turn(a,p,q,1u);if s!=UNSUPPORTED{s= -s;}}
        else {s=turn(a,p,q,0u);}
    }
    if s==UNSUPPORTED {unusable();return min(u,v);}
    if s!=0 {return select(u,v,s<0);}
    // Both projections lie on the same ray. Lexicographic XY increases
    // strictly with projected distance, including the vertical ray.
    if p.x!=q.x{return select(u,v,seed_key(q.x)>seed_key(p.x));}
    if p.y!=q.y{return select(u,v,seed_key(q.y)>seed_key(p.y));}
    return min(u,v);
}
@compute @workgroup_size(64)
fn pick_seed(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    exact_zero=seed_params.count>>31u;
    let fold=seed_params.fold!=0u;
    let count=select(seed_params.count,seed_params.groups,fold);
    let grids=select(seed_params.groups,1u,fold);
    var best=NO_ID;
    for(var i=group.x*64u+lane;i<count;i+=64u*grids){
        if fold{best=choose_seed(best,partials[i]);}
        else if eligible(i){
            best=choose_seed(best,i);
            // Each lane visits ascending indices. Later C/D witnesses cannot
            // improve the first certified witness found by this lane.
            if seed_params.stage>=3u {break;}
        }
    }
    candidates[lane]=best;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if lane<stride{candidates[lane]=choose_seed(candidates[lane],candidates[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {
        if fold{
            atomicStore(&state[seed_params.stage],candidates[0]);
            if candidates[0]==NO_ID {atomicOr(&state[5],4u<<seed_params.stage);}
        }else{partials[group.x]=candidates[0];}
    }
}
