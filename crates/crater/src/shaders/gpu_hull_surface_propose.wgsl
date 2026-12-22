// An approximate candidate is harmless. An accepted result additionally has a verified closed surface.
@compute @workgroup_size(64)
fn propose(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x; let n=info.n;
    if i>=n*n {return;}
    let a=i/n; let b=i%n; proposed[i]=n;
    if a==b {return;}
    let x=xyz(a); let ab=xyz(b)-x;
    var c=n; var normal=vec3<f32>(0.);
    for(var p=0u;p<n;p++){
        if p==a || p==b {continue;}
        let ap=xyz(p)-x;
        if c==n || dot(normal,ap)>0. {
            let candidate=cross(ab,ap);
            if any(candidate!=vec3<f32>(0.)) {c=p;normal=candidate;}
        }
    }
    if c==n {return;}
    // Only a rejection filter; errors here can at worst make closure fail.
    for(var p=0u;p<n;p++){
        let ap=xyz(p)-x;
        if dot(normal,ap)>0.000002*dot(abs(normal),abs(ap)) {return;}
    }
    proposed[i]=c;
}
