const ids3=array<vec3<u32>,20>(vec3<u32>(0u,1u,2u),vec3<u32>(0u,1u,3u),vec3<u32>(0u,2u,3u),vec3<u32>(1u,2u,3u),vec3<u32>(0u,1u,4u),vec3<u32>(0u,2u,4u),vec3<u32>(1u,2u,4u),vec3<u32>(0u,3u,4u),vec3<u32>(1u,3u,4u),vec3<u32>(2u,3u,4u),vec3<u32>(0u,1u,5u),vec3<u32>(0u,2u,5u),vec3<u32>(1u,2u,5u),vec3<u32>(0u,3u,5u),vec3<u32>(1u,3u,5u),vec3<u32>(2u,3u,5u),vec3<u32>(0u,4u,5u),vec3<u32>(1u,4u,5u),vec3<u32>(2u,4u,5u),vec3<u32>(3u,4u,5u));
const ids4=array<vec4<u32>,15>(vec4<u32>(0u,1u,2u,3u),vec4<u32>(0u,1u,2u,4u),vec4<u32>(0u,1u,3u,4u),vec4<u32>(0u,2u,3u,4u),vec4<u32>(1u,2u,3u,4u),vec4<u32>(0u,1u,2u,5u),vec4<u32>(0u,1u,3u,5u),vec4<u32>(0u,2u,3u,5u),vec4<u32>(1u,2u,3u,5u),vec4<u32>(0u,1u,4u,5u),vec4<u32>(0u,2u,4u,5u),vec4<u32>(1u,2u,4u,5u),vec4<u32>(0u,3u,4u,5u),vec4<u32>(1u,3u,4u,5u),vec4<u32>(2u,3u,4u,5u));
fn xybits(p:vec3<u32>,axis:u32)->vec3<u32>{
 if axis==0u{return vec3<u32>(p.yz,0u);}if axis==1u{return vec3<u32>(p.xz,0u);}return vec3<u32>(p.xy,0u);
}
fn signed_orientation(a0:vec3<u32>,b0:vec3<u32>,c0:vec3<u32>,d0:vec3<u32>)->i32{
 let a=canonical(a0);let b=canonical(b0);let c=canonical(c0);let d=canonical(d0);
 if any((a==b)&(b==c)&(c==d)) || all(a==b) || all(a==c) || all(a==d) || all(b==c) || all(b==d) || all(c==d){return 0;}
 return orient3(a,b,c,d);
}
@compute @workgroup_size(64)
fn predicates(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) wg:vec3<u32>){
 let q=wg.x+32768u*wg.y;
 if q>=min(arrayLength(&pairs),atomicLoad(&rep[4])){return;}
 exact_zero=arrayLength(&pairs)>>31u;
 let pair=pairs[q];for(var code=lane;code<75u;code+=64u){
 var v=0i;
 if code<15u{let t=ids4[code];v=signed_orientation(select_point(t.x,pair),select_point(t.y,pair),select_point(t.z,pair),select_point(t.w,pair));}
 else{let t=ids3[(code-15u)%20u];let ax=(code-15u)/20u;
   v=signed_orientation(xybits(select_point(t.x,pair),ax),xybits(select_point(t.y,pair),ax),xybits(select_point(t.z,pair),ax),vec3<u32>(0u,0u,0x3f800000u));
 }
 signs[75u*q+code]=v;
 }
}
