@compute @workgroup_size(64)
// Pivot around each directed edge using exact orientation. A projected noncollinear seed permits the same ordering even at a polygonal facet.
fn nominate(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;let n=info.n;if i>=n*n{return;}let marked=proposed[i];proposed[i]=n;if marked==0u{return;}
 let a=i/n;let b=i%n;let x=point[a].xyz;let y=point[b].xyz;var c=n;
 exact_zero=info.zero;
 for(var k=0u;k<n;k++){
  if k==a||k==b{continue;}
  let p=point[k].xyz;
  if c==n {
   for(var axis=0u;axis<3u;axis++){let o=turn(x,y,p,axis);if o==UNSUPPORTED{return;}if o!=0{c=k;break;}}
  }else{
   let o=orient3(x,y,point[c].xyz,p);
   if o==UNSUPPORTED{return;}
   if o>0 {c=k;}
  }
 }
 proposed[i]=c;
}
