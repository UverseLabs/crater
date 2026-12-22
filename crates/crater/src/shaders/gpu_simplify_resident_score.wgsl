struct Record {
 cost: vec2<u32>, length: vec2<u32>, placed: vec4<u32>, parameter: vec2<u32>,
}
@group(0) @binding(9) var<storage,read_write> records:array<Record>;
fn physical_length(r: ptr<function,array<vec2<u32>,REGISTERS>>, which:u32, project:bool) -> vec2<u32> {
 var v=vec2<u32>(0u);
 for(var axis=0u;axis<3u;axis++){
   let dir=f64_sub((*r)[R_END+axis],(*r)[R_START+axis]);
   var delta=dir;
   if project {delta=f64_sub((*r)[which+axis],(*r)[R_START+axis]);}
   let product=f64_mul(delta,dir);
   if axis==0u {v=product;} else {v=f64_add(v,product);}
 }
 return v;
}
fn physical_t(r:ptr<function,array<vec2<u32>,REGISTERS>>,which:u32,len:vec2<u32>)->vec2<u32>{
 if !u64_lt(F64_1E_30,len){return F64_ZERO;}
 let t=f64_div(physical_length(r,which,true),len);
 return alu(OP_CLAMP01,t,t);
}
fn smaller_signed(a:vec2<u32>,b:vec2<u32>)->bool{
 if (a.x>>31u)!=(b.x>>31u){return (a.x>>31u)==1u;}
 if (a.x>>31u)==1u{return u64_lt(b,a);}
 return u64_lt(a,b);
}
fn update_scored_edge(edge_index:u32) {
    if edge_index >= params.edge_count {
        return;
    }
    let edge = edges[edge_index];
    let low = edge.x;
    let high = edge.y;
    if edge.z != 1u || edge.w!=choice[arrayLength(&choice)-1u] {return;}
    if low == high {
        records[edge_index].cost = F64_NONE;
        return;
    }
    var r:array<vec2<u32>,REGISTERS>;let phase=evaluate_edge(edge,&r);let pc=phase.x;let third=phase.y!=0u;
 let len=physical_length(&r,R_START,false);
 var chosen=R_START;var best=r[params.result_a];var best_t=F64_ZERO;
 var t_known=false;
 if pc>params.first_end {
  var sources=array<u32,3>(R_END,params.point_c,params.point_e);
  var scores=array<u32,3>(params.result_b,params.result_c,params.result_e);
  for(var j=0u;j<3u;j++){
   if j==2u && !third {break;}
   let coord=sources[j];if is_none(&r,coord){continue;}
   let cost=r[scores[j]];
   if u64_lt(cost,best){best=cost;chosen=coord;t_known=false;continue;}
   if u64_eq(cost,best){
    if !t_known{best_t=physical_t(&r,chosen,len);t_known=true;}
    let projection=physical_t(&r,coord,len);
    if smaller_signed(projection,best_t){chosen=coord;best_t=projection;}
   }
  }
 }
 var placed=vec4<u32>(0u);
 for(var j=0u;j<3u;j++){placed[j]=f32_bits_from_f64(r[chosen+j]);}
 records[edge_index]=Record(best,len,placed,physical_t(&r,chosen,len));
}

@group(0) @binding(10) var<storage,read_write> choice:array<u32>;
var<workgroup> candidates:array<u32,64>;
const NO_EDGE:u32=0xffffffffu;
fn first_candidate(a:u32,b:u32)->u32{
 if a==NO_EDGE{return b;}if b==NO_EDGE{return a;}
 let ca=records[a];let cb=records[b];
 if any(ca.cost!=cb.cost){return select(b,a,u64_lt(ca.cost,cb.cost));}
 if any(ca.length!=cb.length){return select(b,a,u64_lt(ca.length,cb.length));}
 let x=edges[a];let y=edges[b];
 if x.x!=y.x{return select(b,a,x.x<y.x);}
 if x.y!=y.y{return select(b,a,x.y<y.y);}
 return min(a,b);
}
@compute @workgroup_size(64)
fn resident_edge_costs(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3<u32>){
 let edge_index=id.x;
 update_scored_edge(edge_index);
 var c=NO_EDGE;
 if edge_index<params.edge_count {let state=edges[edge_index].z;if state==1u||state==2u{c=edge_index;}}
 candidates[lane]=c;
 storageBarrier();workgroupBarrier();
 for(var width=32u;width>0u;width>>=1u){
   if lane<width{candidates[lane]=first_candidate(candidates[lane],candidates[lane+width]);}
   workgroupBarrier();
 }
 if lane==0u{choice[params.vertex_count+group.x]=candidates[0];}
}
