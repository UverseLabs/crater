
// Native optional binary64 interval replay for unresolved broad-phase pairs.
// Only definitive outcomes of the ordinary nondegenerate, noncoplanar CPU
// branches are returned. All other cases retain the exact CPU fallback.
@group(0) @binding(5) var<storage, read> ap: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> at: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> bp: array<vec4<f32>>;
struct Pose { x: vec4<f64>, y: vec4<f64>, z: vec4<f64>, t: vec4<f64> }
@group(0) @binding(8) var<uniform> pose: Pose;

// Each midpoint/radius encloses both contracted and uncontracted evaluation.
// The inflation covers the binary64 rounds in evaluating the bound itself.
struct I { v: f64, r: f64 }
struct V { x: I, y: I, z: I }
const UNIT: f64 = 2e-15lf;
const FLOOR: f64 = 1e-100lf;
fn c(x:f64)->I {return I(x,0);}
fn radius(x:f64)->f64 {return x*(1.0lf+8e-15lf)+FLOOR;}
fn lo(a:I)->f64{return a.v-radius(a.r+UNIT*abs(a.v));}
fn hi(a:I)->f64{return a.v+radius(a.r+UNIT*abs(a.v));}
fn add(a:I,b:I)->I{return I(a.v+b.v,radius(a.r+b.r+UNIT*(abs(a.v)+abs(b.v))));}
fn neg(a:I)->I{return I(-a.v,a.r);}
fn sub(a:I,b:I)->I{return add(a,neg(b));}
fn mul(a:I,b:I)->I{return I(a.v*b.v,radius(abs(a.v)*b.r+abs(b.v)*a.r+a.r*b.r+UNIT*abs(a.v*b.v)));}
fn divi(a:I,b:I)->I{
    let d=abs(b.v)-radius(b.r+UNIT*abs(b.v));
    // Every call site first proves the divisor interval excludes [-FLOOR,FLOOR].
    let v=a.v/b.v;
    return I(v,radius((a.r+abs(v)*b.r)/d+UNIT*abs(v)));
}
fn span(l:f64,h:f64)->I{
    let v=(l+h)*0.5lf;
    return I(v,radius(max(abs(v-l),abs(h-v))+UNIT*(abs(l)+abs(h))));
}
fn ab(a:I)->I{return I(abs(a.v),a.r);}
fn max_i(a:I,b:I)->I{return I(max(a.v,b.v),max(a.r,b.r));}
fn min_i(a:I,b:I)->I{return I(min(a.v,b.v),max(a.r,b.r));}
fn sq(a:I)->I{return mul(a,a);}
fn root_i(a:I)->I{
    let l=sqrt(max(0.0lf,lo(a)));let h=sqrt(max(0.0lf,hi(a)));
    return span(max(0.0lf,l-radius(UNIT*l)),h+radius(UNIT*h));
}
fn v3(p:vec3<f64>)->V{return V(c(p.x),c(p.y),c(p.z));}
// A storage load/conversion may flush a binary32 subnormal. Charge that
// displacement before multiplying a coordinate by an arbitrary pose column.
fn stored_word(x:f32)->I{
    let v=f64(x);
    return I(v,select(0.0lf,1.1754943508222875e-38lf,abs(v)<=1.1754943508222875e-38lf));
}
fn stored(p:vec3<f32>)->V{return V(stored_word(p.x),stored_word(p.y),stored_word(p.z));}
fn va(a:V,b:V)->V{return V(add(a.x,b.x),add(a.y,b.y),add(a.z,b.z));}
fn vs(a:V,b:V)->V{return V(sub(a.x,b.x),sub(a.y,b.y),sub(a.z,b.z));}
fn vm(a:V,b:I)->V{return V(mul(a.x,b),mul(a.y,b),mul(a.z,b));}
fn vd(a:V,b:I)->V{return V(divi(a.x,b),divi(a.y,b),divi(a.z,b));}
fn dt(a:V,b:V)->I{return add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z));}
fn cp(a:V,b:V)->V{return V(sub(mul(a.y,b.z),mul(a.z,b.y)),sub(mul(a.z,b.x),mul(a.x,b.z)),sub(mul(a.x,b.y),mul(a.y,b.x)));}
fn length_i(a:V)->I{return root_i(dt(a,a));}
fn maxabs(a:V)->I{return max_i(ab(a.x),max_i(ab(a.y),ab(a.z)));}
fn axis(n:V)->u32{
    let x=ab(n.x);let y=ab(n.y);let z=ab(n.z);
    if lo(x)>max(hi(y),hi(z)){return 0u;}
    if lo(y)>max(hi(x),hi(z)){return 1u;}
    if lo(z)>max(hi(x),hi(y)){return 2u;}
    return 3u;
}
fn orient(a:V,b:V,ax:u32)->I{
    if ax==0u{return sub(mul(a.y,b.z),mul(a.z,b.y));}
    if ax==1u{return sub(mul(a.x,b.z),mul(a.z,b.x));}
    return sub(mul(a.x,b.y),mul(a.y,b.x));
}
fn proj_len(a:V,ax:u32)->I{
    if ax==0u{return root_i(add(sq(a.y),sq(a.z)));}
    if ax==1u{return root_i(add(sq(a.x),sq(a.z)));}
    return root_i(add(sq(a.x),sq(a.y)));
}
fn mapped(p:vec3<f32>)->V{
    let v=stored(p);
    return va(va(va(vm(v3(pose.x.xyz),v.x),vm(v3(pose.y.xyz),v.y)),vm(v3(pose.z.xyz),v.z)),v3(pose.t.xyz));
}
struct Tri { p:array<V,3>, n:V, scale:I, norm:I, ax:u32, valid:bool }
fn triangle(a:V,b:V,d:V)->Tri{
    let abv=vs(b,a);let ac=vs(d,a);
    let scale=max_i(maxabs(abv),maxabs(ac));
    var t:Tri;t.p=array<V,3>(a,b,d);
    if !(lo(scale)>1e-20lf && hi(scale)<1e12lf){return t;}
    let e=vd(abv,scale);let f=vd(ac,scale);
    let edge=max_i(length_i(e),max_i(length_i(f),length_i(vs(f,e))));
    let n=cp(e,f);let nlen=length_i(n);
    if !(lo(nlen)>max(FLOOR,hi(mul(c(1.4210854715202004e-14lf),sq(edge))))){return t;}
    t.scale=max_i(length_i(abv),max_i(length_i(ac),length_i(vs(d,b))));
    t.n=vd(n,nlen);t.norm=length_i(t.n);t.ax=axis(t.n);t.valid=t.ax<3u;
    return t;
}
fn distances(t:Tri,o:Tri)->array<I,3>{
    return array<I,3>(dt(t.n,vs(o.p[0],t.p[0])),dt(t.n,vs(o.p[1],t.p[0])),dt(t.n,vs(o.p[2],t.p[0])));
}
fn same_side(d:array<I,3>,tol:f64)->bool{
    return min(lo(d[0]),min(lo(d[1]),lo(d[2])))>tol || max(hi(d[0]),max(hi(d[1]),hi(d[2]))) < -tol;
}
fn clamp01(a:I)->I{return span(clamp(lo(a),0.0lf,1.0lf),clamp(hi(a),0.0lf,1.0lf));}
fn lerpi(a:V,b:V,t:I)->V{return va(vm(a,sub(c(1),t)),vm(b,t));}
fn reconstruct(t:Tri,w:V)->V{return va(va(vm(t.p[0],w.x),vm(t.p[1],w.y)),vm(t.p[2],w.z));}

// For nonnegative weights with |sum(w) - 1| <= sum_error, project every
// source corner relative to p onto a fixed axis h. If all three exceed L>0,
// the reconstructed point is at least (1-E)L - E |h.p| away in that
// projection. This retains the correlation between the three affine weights
// when independent coordinate intervals have become too wide.
fn beyond_affine_hull(t: Tri, p: V, limit: f64, sum_error: f64) -> bool {
    if !(sum_error < 0.125lf) { return false; }
    let coord = max_i(maxabs(p), max_i(maxabs(t.p[0]), max_i(maxabs(t.p[1]), maxabs(t.p[2]))));
    for (var j = 0u; j < 3u; j++) {
        let e = vs(t.p[(j + 1u) % 3u], t.p[j]);
        var axis_values = vec3<f64>(-e.y.v, e.x.v, 0);
        if t.ax == 0u { axis_values = vec3<f64>(0, -e.z.v, e.y.v); }
        if t.ax == 1u { axis_values = vec3<f64>(-e.z.v, 0, e.x.v); }
        // Any fixed binary64 vector suffices: its direction is only a guess.
        let magnitude = max(abs(axis_values.x), max(abs(axis_values.y), abs(axis_values.z)));
        if !(magnitude > FLOOR) { continue; }
        let h = v3(axis_values / magnitude);
        let d0 = dt(h,vs(t.p[0],p));
        let d1 = dt(h,vs(t.p[1],p));
        let d2 = dt(h,vs(t.p[2],p));
        let lower = max(min(lo(d0),min(lo(d1),lo(d2))), -max(hi(d0),max(hi(d1),hi(d2))));
        if !(lower > 0.0lf) { continue; }
        let span_lower = mul(sub(c(1),c(sum_error)),c(lower));
        // The three products and two sums per coordinate in reconstruct,
        // the coordinate subtraction and the CPU norm each have < 16u
        // relative/absolute error here (nonnegative weights sum to <= 1+E,
        // |h_i| <= 1). The allowance below exceeds their combined roundoff.
        let roundoff = mul(c(1e-12lf),add(coord,c(limit)));
        let bound = add(add(mul(c(sum_error),ab(dt(h,p))),roundoff),mul(c(limit),length_i(h)));
        if lo(span_lower) > hi(bound) { return true; }
    }
    return false;
}

// The CPU's closest point comes from one of four successive Gram/refined
// weight vectors (when all weights are non-negative), or one of three
// clamped edge projections. Enclose every choice; no tie resolution needed.
fn closest_beyond(t:Tri,p:V,limit:f64)->bool{
    let e=vs(t.p[1],t.p[0]);let f=vs(t.p[2],t.p[0]);let q=vs(p,t.p[0]);
    let ee=dt(e,e);let ef=dt(e,f);let ff=dt(f,f);let qe=dt(q,e);let qf=dt(q,f);
    let det=sub(mul(ee,ff),sq(ef));
    if !(lo(det)>max(FLOOR,hi(mul(c(2.220446049250313e-16lf),sq(max_i(ee,ff)))))){return false;}
    let v=divi(sub(mul(ff,qe),mul(ef,qf)),det);
    let u=divi(sub(mul(ee,qf),mul(ef,qe)),det);
    var w=V(sub(sub(c(1),v),u),v,u);
    // The exact sum of (1-v-u, v, u) is one. Bound the two rounded
    // subtractions separately, then bound every possible residual update.
    var sum_error=hi(mul(c(1e-14lf),add(c(1),add(ab(v),ab(u)))));
    var possible_close=false;
    let ax=axis(cp(e,f));
    if ax==3u{return false;}
    let den=orient(e,f,ax);
    if !(lo(ab(den))>FLOOR){return false;}
    for(var j=0u;j<4u;j++){
        let r=vs(p,reconstruct(t,w));
        if min(hi(w.x),min(hi(w.y),hi(w.z)))>=0.0lf && !(lo(length_i(r))>limit){possible_close=true;}
        if j<3u{
            let db=divi(orient(r,f,ax),den);let dc=divi(orient(e,r,ax),den);
            // (-db-dc, db, dc) sums to zero before rounding. Charge the
            // subtraction and the three additions to the weights' sum.
            let weights=add(ab(w.x),add(ab(w.y),ab(w.z)));
            let corrections=mul(c(3),add(ab(db),ab(dc)));
            sum_error=hi(add(c(sum_error),mul(c(1e-14lf),add(weights,corrections))));
            w=va(w,V(sub(neg(db),dc),db,dc));
        }
    }
    if possible_close {
        // The clamped segment weights also have nonnegative entries and
        // a sum within a few binary64 ulps of one.
        return beyond_affine_hull(t,p,limit,max(sum_error,1e-14lf));
    }
    for(var j=0u;j<3u;j++){
        let k=(j+1u)%3u;let start=t.p[j];let ed=vs(t.p[k],start);
        let denom=dt(ed,ed);
        if !(lo(denom)>FLOOR){return false;}
        let tparam=clamp01(divi(dt(vs(p,start),ed),denom));
        var w0=vec3<f64>(0);var w1=vec3<f64>(0);w0[j]=1;w1[k]=1;
        let near=reconstruct(t,lerpi(v3(w0),v3(w1),tparam));
        if !(lo(length_i(vs(p,near)))>limit){return false;}
    }
    return true;
}
// 0 = certainly absent at both tolerances, 1 = certainly present on the
// first (feature-tolerance) pass, 2 = exact host fallback required.
fn edge_result(s:V,e:V,ds:I,de:I,t:Tri,ft:I,pt:I)->u32{
    let plane=hi(mul(pt,t.norm));
    if lo(ds)>plane && lo(de)>plane || hi(ds)< -plane && hi(de)< -plane {return 0u;}
    if !(lo(length_i(vs(e,s)))>hi(ft)){return 2u;}
    // These opposite signs exclude the CPU proximity/coplanar branches on
    // both passes. Near-plane endpoints or a tied interpolation branch abstain.
    if !((lo(ds)>plane && hi(de)< -plane)||(lo(de)>plane && hi(ds)< -plane)){return 2u;}
    if !(lo(ab(sub(ds,de)))>FLOOR){return 2u;}
    var p:V;
    if hi(ab(ds))<lo(ab(de)){p=lerpi(s,e,clamp01(divi(ds,sub(ds,de))));}
    else if hi(ab(de))<lo(ab(ds)){p=lerpi(e,s,clamp01(divi(de,sub(de,ds))));}
    else {return 2u;}
    let o=orient(vs(t.p[1],t.p[0]),vs(t.p[2],t.p[0]),t.ax);
    if !(lo(ab(o))>FLOOR){return 2u;}
    var inside=true;var outside=false;
    for(var j=0u;j<3u;j++){
        let ed=vs(t.p[(j+1u)%3u],t.p[j]);
        let test=mul(c(sign(o.v)),orient(ed,vs(p,t.p[j]),t.ax));
        let side=add(test,mul(ft,max_i(proj_len(ed,t.ax),ft)));
        inside=inside && lo(side)>=0.0lf;outside=outside || hi(side)<0.0lf;
    }
    if inside{return 1u;}
    if outside && closest_beyond(t,p,hi(pt)){return 0u;}
    return 2u;
}
fn resolve(ia:u32,ib:u32)->u32{
    let av=at[ia];let bv=b_triangles[ib];
    let a=triangle(stored(ap[av.x].xyz),stored(ap[av.y].xyz),stored(ap[av.z].xyz));
    let b=triangle(mapped(bp[bv.x].xyz),mapped(bp[bv.y].xyz),mapped(bp[bv.z].xyz));
    if !a.valid || !b.valid{return 2u;}
    let ft=mul(c(1.4210854715202004e-14lf),min_i(a.scale,b.scale));
    // Upper bound on pair_tolerance at both passes. Global unbounded
    // coordinates, ill-conditioned denominators and uncertain comparisons
    // only enlarge enclosures, and never authorize a decision.
    var extent=0.0lf;
    for(var i=0u;i<3u;i++){
        for(var j=0u;j<3u;j++){extent=max(extent,hi(maxabs(vs(a.p[i],b.p[j]))));}
    }
    extent=max(extent,max(hi(a.scale),hi(b.scale)));
    let pt=max_i(ft,add(c(pose.x.w),mul(c(pose.y.w),c(extent))));
    let da=distances(b,a);let db=distances(a,b);
    if same_side(da,hi(mul(pt,b.norm)))||same_side(db,hi(mul(pt,a.norm))){return 0u;}
    let scale=max_i(a.scale,b.scale);
    if !(lo(scale)>FLOOR){return 2u;}
    let angular=max_i(divi(pt,scale),c(1.4210854715202004e-14lf));
    if !(lo(length_i(cp(a.n,b.n)))>hi(mul(mul(angular,a.norm),b.norm))){return 2u;}
    var undecided=false;
    for(var j=0u;j<3u;j++){
        let k=(j+1u)%3u;
        let ea=edge_result(a.p[j],a.p[k],da[j],da[k],b,ft,pt);
        let eb=edge_result(b.p[j],b.p[k],db[j],db[k],a,ft,pt);
        if ea==1u||eb==1u{
            let crosses_a=min(hi(da[0]),min(hi(da[1]),hi(da[2])))<0.0lf &&
                max(lo(da[0]),max(lo(da[1]),lo(da[2])))>0.0lf;
            let crosses_b=min(hi(db[0]),min(hi(db[1]),hi(db[2])))<0.0lf &&
                max(lo(db[0]),max(lo(db[1]),lo(db[2])))>0.0lf;
            if crosses_a && crosses_b{return 1u;}
            return 2u;
        }
        undecided=undecided||ea==2u||eb==2u;
    }
    return select(0u,2u,undecided);
}

