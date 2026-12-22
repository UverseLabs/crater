var<private> current:u32;
var<private> pt:array<vec3<f32>,6>;
var<private> invalid:bool;
fn sort2(x:ptr<function,u32>,y:ptr<function,u32>)->i32{if *x>*y{let t=*x;*x=*y;*y=t;return -1;}return 1;}
fn read_sign(k:u32)->i32{let s=signs[current*75u+k];if abs(s)>1{invalid=true;return 0;}return s;}
fn choose2(a:u32)->u32{return a*(a-1u)/2u;}
fn choose3(a:u32)->u32{return a*(a-1u)*(a-2u)/6u;}
fn choose4(a:u32)->u32{return a*(a-1u)*(a-2u)*(a-3u)/24u;}
fn o2(x:u32,y:u32,z:u32,axis:u32)->i32{
 if x==y || x==z || y==z{return 0;}
 var a=x;var b=y;var c=z;var s=sort2(&a,&b);s*=sort2(&b,&c);s*=sort2(&a,&b);
 return s*read_sign(15u+axis*20u+a+choose2(b)+choose3(c));
}
fn o3(x:u32,y:u32,z:u32,w:u32)->i32{
 if x==y || x==z || x==w || y==z || y==w || z==w{return 0;}
 var a=x;var b=y;var c=z;var d=w;var s=sort2(&a,&b);s*=sort2(&c,&d);s*=sort2(&a,&c);s*=sort2(&b,&d);s*=sort2(&b,&c);
 return s*read_sign(a+choose2(b)+choose3(c)+choose4(d));
}
fn axis_for(t:vec3<u32>)->u32{
 for(var i=0u;i<3u;i++){if o2(t.x,t.y,t.z,i)!=0{return i;}}
 invalid=true;return 0u;
}
fn projectf(p:vec3<f32>,axis:u32)->vec2<f32>{if axis==0u{return p.yz;}if axis==1u{return p.xz;}return p.xy;}
fn box_has(a:u32,b:u32,p:u32,axis:u32)->bool{
 let x=projectf(pt[a],axis);let y=projectf(pt[b],axis);let q=projectf(pt[p],axis);return all(q>=min(x,y)) && all(q<=max(x,y));
}
fn segmeet(a:u32,b:u32,c:u32,d:u32,axis:u32)->bool{
 let q=o2(a,b,c,axis);let s=o2(a,b,d,axis);let t=o2(c,d,a,axis);let u=o2(c,d,b,axis);
 return (q*s<0 && t*u<0) || (q==0 && box_has(a,b,c,axis)) || (s==0 && box_has(a,b,d,axis)) || (t==0 && box_has(c,d,a,axis)) || (u==0 && box_has(c,d,b,axis));
}
fn concordant(a:i32,b:i32,c:i32)->bool{return min(a,min(b,c))>=0 || max(a,max(b,c))<=0;}
fn in_tri(p:u32,t:vec3<u32>,axis:u32)->bool{return concordant(o2(t.x,t.y,p,axis),o2(t.y,t.z,p,axis),o2(t.z,t.x,p,axis));}
fn segtri(p:u32,q:u32,t:vec3<u32>)->u32{
 let x=o3(t.x,t.y,t.z,p);let y=o3(t.x,t.y,t.z,q);
 if x!=0 && x==y{return 0u;}
 if x==0 && y==0{let axis=axis_for(t);
  if in_tri(p,t,axis)||in_tri(q,t,axis){return 1u;}
  for(var k=0u;k<3u;k++){if segmeet(p,q,t[k],t[(k+1u)%3u],axis){return 1u;}}return 0u;}
 let l=o3(p,q,t.x,t.y);let m=o3(p,q,t.y,t.z);let n=o3(p,q,t.z,t.x);
 if concordant(l,m,n){return select(1u,2u,x*y*l*m*n!=0);}return 0u;
}
fn wedge(t:vec3<u32>,x:u32)->bool{
 if o3(t.x,t.y,t.z,x)!=0{return false;}let axis=axis_for(t);
 let a=o2(t.x,t.y,x,axis);let b=o2(t.x,t.z,x,axis);
 return (a==0||a==o2(t.x,t.y,t.z,axis)) && (b==0||b==o2(t.x,t.z,t.y,axis));
}
fn oneside(t:vec3<u32>,b:vec3<u32>)->bool{
 let x=o3(t.x,t.y,t.z,b.x);return x!=0 && x==o3(t.x,t.y,t.z,b.y) && x==o3(t.x,t.y,t.z,b.z);
}
fn kind()->u32{
 var a=vec3<u32>(0,1,2);var b=vec3<u32>(3,4,5);var ma=vec3<u32>(3u);var mb=vec3<u32>(3u);var count=0u;
 for(var i=0u;i<3u;i++){for(var j=0u;j<3u;j++){if all(pt[a[i]]==pt[b[j]]){ma[i]=j;mb[j]=i;count++;break;}}}
 if count==3u{return 5u;}
 if count==2u{var i=0u;var j=0u;while ma[i]!=3u{i++;}while mb[j]!=3u{j++;}
  if o3(a.x,a.y,a.z,b[j])!=0{return 0u;}let axis=axis_for(a);
  let u=a[(i+1u)%3u];let w=a[(i+2u)%3u];return select(0u,4u,o2(u,w,a[i],axis)==o2(u,w,b[j],axis));}
 if count==1u{
  var i=0u;while ma[i]==3u{i++;}let j=ma[i];a=vec3<u32>(a[i],a[(i+1u)%3u],a[(i+2u)%3u]);b=vec3<u32>(b[j],b[(j+1u)%3u],b[(j+2u)%3u]);
  let oc=o3(a.x,a.y,a.z,b.y);if oc!=0 && oc==o3(a.x,a.y,a.z,b.z){return 0u;}
  let oa=o3(b.x,b.y,b.z,a.y);if oa!=0 && oa==o3(b.x,b.y,b.z,a.z){return 0u;}
  return select(0u,3u,segtri(a.y,a.z,b)>0u || segtri(b.y,b.z,a)>0u || wedge(b,a.y)||wedge(b,a.z)||wedge(a,b.y)||wedge(a,b.z));}
 if oneside(a,b)||oneside(b,a){return 0u;}
 var best=0u;for(var k=0u;k<3u;k++){
   best=max(best,segtri(a[k],a[(k+1u)%3u],b));if best==2u{return 1u;}
   best=max(best,segtri(b[k],b[(k+1u)%3u],a));if best==2u{return 1u;}}
 return select(0u,2u,best!=0u);
}
@compute @workgroup_size(64)
fn contact_kind(@builtin(global_invocation_id) gid:vec3<u32>){
 current=gid.x;if current>=min(cfg.count,atomicLoad(&rep[4])){return;}
 let pair=pairs[current];for(var i=0u;i<6u;i++){pt[i]=bitcast<vec3<f32>>(select_point(i,pair));}
 invalid=false;let t=kind();if invalid{atomicOr(&rep[3],64u);return;}
 if t!=0u{let slot=atomicAdd(&rep[8],1u);if slot>=cfg.size{atomicOr(&rep[3],128u);return;}
 contacts[slot]=vec4<u32>(pair.x+1u,pair.y,t,0u);}
}
fn precedes(a:vec4<u32>,b:vec4<u32>)->bool{
 if a.x==0u{return false;}if b.x==0u{return true;}
 return a.x<b.x || (a.x==b.x && (a.y<b.y || (a.y==b.y && a.z<b.z)));
}
@compute @workgroup_size(64)
fn sort_contacts(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;let j=i^cfg.sortj;if j<=i || j>=cfg.size{return;}
 let a=contacts[i];let b=contacts[j];let asc=(i&cfg.sortk)==0u;
 if (asc && precedes(b,a)) || (!asc && precedes(a,b)){contacts[i]=b;contacts[j]=a;}
}
@compute @workgroup_size(64)
fn pack_contacts(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if i>=min(atomicLoad(&rep[8]),cfg.size){return;}let c=contacts[i];
 signs[i*3u]=i32(c.x-1u);signs[i*3u+1u]=i32(c.y);signs[i*3u+2u]=i32(c.z);
}

