@compute @workgroup_size(64)
fn rows(@builtin(global_invocation_id) id:vec3<u32>){
    let a=id.x;let n=info.n;if a>=n{return;}
    var degree=0u;
    for(var b=0u;b<n;b++){
        if edge[a*n+b].w!=1u{continue;}
        if edge[b*n+a].w!=1u{degree=n;break;}
        proposed[a*n+degree]=b;degree++;
    }
    proposed[a*n+n-1u]=degree;
}