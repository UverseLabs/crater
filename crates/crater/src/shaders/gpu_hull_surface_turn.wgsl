
fn proj(p:vec3<u32>,d:u32)->vec3<u32>{
    if d==0u {return vec3<u32>(p.yz,0u);}
    if d==1u {return vec3<u32>(p.zx,0u);}
    return vec3<u32>(p.xy,0u);
}
fn turn(a:vec3<u32>,b:vec3<u32>,c:vec3<u32>,axis:u32)->i32{
    return orient3(proj(a,axis),proj(b,axis),proj(c,axis),vec3<u32>(0u,0u,0x3f800000u));
}