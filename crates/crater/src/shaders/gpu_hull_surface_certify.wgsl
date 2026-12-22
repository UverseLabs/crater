
@compute @workgroup_size(64)
fn certify(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;let n=info.n;
    if i>=n*n {return;}
    edge[i]=vec4<u32>(n);
    let c=proposed[i]; if c>=n {return;}
    exact_zero=info.zero;
    let a=i/n;let b=i%n;let x=point[a].xyz;let y=point[b].xyz;let z=point[c].xyz;
    let ab=xyz(b)-xyz(a);let ac=xyz(c)-xyz(a);let normal=abs(cross(ab,ac));
    var axis=0u; if normal.y>normal.x {axis=1u;} if normal.z>normal[axis] {axis=2u;}
    let sign=turn(x,y,z,axis);
    if sign==0 || sign==UNSUPPORTED {return;}
    var key=vec3<u32>(n);
    var behind=false;
    for(var p=0u;p<n;p++){
        var value=0;
        if p!=a && p!=b && p!=c {value=orient3(x,y,z,point[p].xyz);}
        if value>0 {return;}
        if value<0 {behind=true;continue;}
        if p!=a && p!=b && p!=c {
            let dir=turn(x,y,point[p].xyz,axis);
            if dir!=sign && (dir!=0 || p<min(a,b) || p>max(a,b)) {return;}
        }
        if key.x==n {key.x=p;}
        else if key.y==n {key.y=p;}
        else if key.z==n {
            let plane=turn(point[key.x].xyz,point[key.y].xyz,point[p].xyz,axis);
            if plane==UNSUPPORTED {return;}
            if plane!=0 {key.z=p;}
        }
    }
    if behind && key.z<n {edge[i]=vec4<u32>(key,1u);}
}
