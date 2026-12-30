struct Run { vertices:u32, edges:u32, faces:u32, count:u32 }
struct Record { cost:vec2<u32>, length:vec2<u32>, placed:vec4<u32>, parameter:vec2<u32> }
@group(0) @binding(0) var<uniform> cfg:Run;
@group(0) @binding(1) var<storage, read_write> pos:array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> faces:array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> edges:array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> rec:array<Record>;
@group(0) @binding(5) var<storage, read_write> q:array<u32>;
@group(0) @binding(6) var<storage, read_write> state:array<u32>;
@group(0) @binding(7) var<storage, read_write> marks:array<u32>;
const NIL:u32=0xffffffffu;
fn less64(a:vec2<u32>,b:vec2<u32>)->bool {return a.x<b.x || (a.x==b.x && a.y<b.y);}
fn precedes(i:u32,j:u32)->bool {
 let a=rec[i];let b=rec[j];if(any(a.cost!=b.cost)){return less64(a.cost,b.cost);}
 if(any(a.length!=b.length)){return less64(a.length,b.length);}
 let x=edges[i];let y=edges[j];return x.x<y.x || (x.x==y.x && x.y<y.y);
}
// Invalidated heap entries still affect the public stale-pop counter. A record
// contains the original sort key, including both endpoint versions.
fn key_word(edge:u32,k:u32)->u32 {
 let e=edges[edge];let r=rec[edge];
 switch k {case 0u:{return r.cost.x;}case 1u:{return r.cost.y;}
 case 2u:{return r.length.x;}case 3u:{return r.length.y;}
 case 4u:{return e.x;}case 5u:{return e.y;}case 6u:{return pos[e.x].w;}
 default:{return pos[e.y].w;}}
}

// A retired key counts if a later pop at a greater key would have removed it.
// Keys are stored exactly as in the original heap. Endpoint versions and
// collapse ordinals are bounded by half the 32,768 source-face limit.
fn threshold_key(rank:u32)->u32{return affected_base()+cfg.faces+8u*rank;}
fn note_current(best:u32){
 let rank=state[1];let base=threshold_key(rank);
 var replace=state[13]<=rank;
 if !replace{
   for(var k=0u;k<8u;k++){let value=key_word(best,k);let current=marks[base+k];
     if value!=current{replace=value>current;break;}}
 }
 if replace{for(var k=0u;k<8u;k++){marks[base+k]=key_word(best,k);}}
 state[13]=rank+1u;
}
fn count_retired(){
 let entries=state[10];let n=state[13];
 for(var j=n;j>1u;j--){
   let dst=threshold_key(j-2u);let src=dst+8u;var replace=false;
   for(var k=0u;k<8u;k++){let a=marks[dst+k];let b=marks[src+k];if a!=b{replace=a<b;break;}}
   if replace{for(var k=0u;k<8u;k++){marks[dst+k]=marks[src+k];}}
 }
 let head=16u+8u*cfg.count;var write=0u;
 for(var i=0u;i<entries;i++){
   let base=head+8u*i;let first=state[base+7u]>>16u;var popped=false;
   if first<n{
    let reference=threshold_key(first);
    for(var k=0u;k<8u;k++){var old=state[base+k];if k==7u{old&=65535u;}
     let boundary=marks[reference+k];if old!=boundary{popped=old<boundary;break;}}
   }
   if popped{state[11]++;}
   else{
    if write!=i{for(var k=0u;k<8u;k++){state[head+8u*write+k]=state[base+k];}}
    write++;
   }
 }
 state[10]=write;
}
fn save_stale(edge:u32){
 let start=16u+8u*cfg.count;
 if start+8u*(1u+state[10])>arrayLength(&state){
  count_retired();if start+8u*(1u+state[10])>arrayLength(&state){state[0]=5u;return;}
 }
 let offset = start + 8u * state[10];
 let endpoints = edges[edge].xy;
 let cost = rec[edge].cost;
 let length = rec[edge].length;
 state[offset] = cost.x;
 state[offset + 1u] = cost.y;
 state[offset + 2u] = length.x;
 state[offset + 3u] = length.y;
 state[offset + 4u] = endpoints.x;
 state[offset + 5u] = endpoints.y;
 state[offset + 6u] = pos[endpoints.x].w;
 state[offset + 7u] = pos[endpoints.y].w | ((state[1] + 1u) << 16u);
 state[10]++;
}
// Scale each face independently. Only well-separated decisions pass this
// filter. 2e-5 bounds component error for angles built from normalized
// f32 edges (32 binary32 roundoffs suffice when edge magnitudes are normal).
fn direction(a:vec3<f32>,b:vec3<f32>,c:vec3<f32>)->vec4<f32>{
 let e=b-a;let f=c-a;let g=c-b;let v=max(max(abs(e),abs(f)),abs(g));
 let m=max(v.x,max(v.y,v.z));if(!(m>1e-9 && m<1e9)){return vec4<f32>(0.);}
 let n=cross(e/m,f/m);return vec4<f32>(n,1.);
}
fn geom(src:vec3<u32>,low:u32,high:u32,p:vec3<f32>)->u32{
 var old:array<vec3<f32>,3>;var dst:array<vec3<f32>,3>;
 for(var j=0u;j<3u;j++){let id=src[j];old[j]=bitcast<vec3<f32>>(pos[id].xyz);dst[j]=select(old[j],p,id==low||id==high);}
 let a=direction(old[0],old[1],old[2]);let b=direction(dst[0],dst[1],dst[2]);
 if(a.w==0.||b.w==0.||max(abs(b.x),max(abs(b.y),abs(b.z)))<1e-4){return 3u;}
 let d=dot(a.xyz,b.xyz);let eps=vec3<f32>(0.00002);
 let err=dot(eps,abs(a.xyz)+abs(b.xyz)+eps)+1e-6*dot(abs(a.xyz),abs(b.xyz))+1e-14;
 if(d>err){return 0u;} if(d < -err){return 1u;}return 3u;
}
fn has(f:vec3<u32>,v:u32)->bool{return any(f==vec3<u32>(v));}

// Immutable incidence rows use original source IDs. A representative's circular
// member list covers every source vertex that has collapsed into it.
fn row_offset_base()->u32{return cfg.vertices+(cfg.edges+63u)/64u;}
fn entries_base()->u32{return row_offset_base()+cfg.vertices+1u;}
fn next_base()->u32{return entries_base()+3u*cfg.faces;}
fn seen_base()->u32{return next_base()+cfg.vertices;}
fn affected_base()->u32{return seen_base()+cfg.faces;}
// Only the selected transition's lane zero builds and consumes this sorted list.
// Wider vertex fans continue in the existing storage array at their original offsets.
var<workgroup> local_faces: array<u32, 64>;
fn affected_face(index: u32) -> u32 {
    if index < 64u { return local_faces[index]; }
    return marks[affected_base() + index];
}
fn store_affected_face(index: u32, face: u32) {
    if index < 64u { local_faces[index] = face; }
    else { marks[affected_base() + index] = face; }
}
fn collect_faces(rep:u32,epoch:u32,first:u32)->u32{
 var n=first;var v=rep;
 loop{
  let end=marks[row_offset_base()+v+1u];
  for(var k=marks[row_offset_base()+v];k<end;k++){
   let face=marks[entries_base()+k];if marks[seen_base()+face]==epoch{continue;}
   let current=faces[face].xyz;
   if current.x==NIL||!has(current,rep){continue;}
   marks[seen_base()+face]=epoch;
   // Increasing source order retains the original priority among distinct
   // face violations and among the two removed triangles of a collapse.
   var j = n;
   loop {
       if j == 0u { break; }
       let previous = affected_face(j - 1u);
       if previous <= face { break; }
       store_affected_face(j, previous);
       j--;
   }
   store_affected_face(j, face);
   n++;
  }
  v=marks[next_base()+v];if v==rep{break;}
 }
 return n;
}
fn touched_base()->u32{return affected_base()+cfg.faces+8u*(cfg.count+1u);}
fn edge_rows_base()->u32{return touched_base()+cfg.vertices;}
fn incident_edges()->u32{return edge_rows_base()+cfg.vertices+1u;}
fn edge_seen()->u32{return incident_edges()+2u*cfg.edges;}
fn edge_list()->u32{return edge_seen()+cfg.edges;}
// Every surviving edge ID remains incident to the current representative of
// each original endpoint. Its original endpoint rows therefore provide a
// superset of the current incident edges of a representative's source cluster.
fn collect_edges(lo:u32,hi:u32,epoch:u32)->u32{
 var n=0u;
 // Edges on a neighboring vertex can re-enter only after a rejection.
 // Before the first such event, the original scan emits only endpoint rows.
 let retry_neighbors = (state[2] | state[3] | state[4]) != 0u;
 for(var j=0u;j<state[14];j++){
  let root=marks[touched_base()+j];
  if !retry_neighbors && root != lo && root != hi { continue; }
  var member=root;
  loop{
   let end=marks[edge_rows_base()+member+1u];
   for(var i=marks[edge_rows_base()+member];i<end;i++){
    let id=marks[incident_edges()+i];if marks[edge_seen()+id]==epoch{continue;}
    let e=edges[id];if e.z==0u||(e.x!=root&&e.y!=root){continue;}
    // Neighbor-only edges can change only when a past rejection becomes eligible again.
    if root!=lo&&root!=hi&&e.z!=3u{continue;}
    marks[edge_seen()+id]=epoch;marks[edge_list()+n]=id;n++;
   }
   member=marks[next_base()+member];if member==root{break;}
  }
 }
 return n;
}
fn tag_vertex(v:u32,flags:u32,epoch:u32)->bool{
 let prior=marks[v];if (prior>>2u)!=epoch{marks[touched_base()+state[14]]=v;state[14]++;}let bits=select(0u,prior&3u,(prior>>2u)==epoch);
 let combined=bits|flags;marks[v]=(epoch<<2u)|combined;
 return bits!=3u&&combined==3u;
}
@compute @workgroup_size(1)
fn advance() {
 if(state[0]!=0u || state[1]>=cfg.count){return;}
 var best=NIL;
 for(var j=0u;j<(cfg.edges+63u)/64u;j++){
    let candidate=marks[cfg.vertices+j];if candidate==NIL{continue;}
    if best==NIL||precedes(candidate,best){best=candidate;}
 }
 advance_selected(best, false);
}

var<workgroup> group_best: array<u32, 64>;
var<workgroup> complete: u32;

fn minimum_live(a: u32, b: u32) -> u32 {
    if a == NIL { return b; }
    if b == NIL { return a; }
    if precedes(a, b) { return a; }
    if precedes(b, a) { return b; }
    // The serial walk visits original edge groups in ascending source order.
    return min(a, b);
}

// First choose the same record as a serial walk over every group winner,
// including its ordering of ties. Then try the bounded parallel transition.
@compute @workgroup_size(64)
fn advance_cooperative(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { complete = u32(state[0] != 0u || state[1] >= cfg.count); }
    if workgroupUniformLoad(&complete) != 0u { return; }
    var best = NIL;
    for (var j = lane; j < (cfg.edges + 63u) / 64u; j += 64u) {
        best = minimum_live(best, marks[cfg.vertices + j]);
    }
    group_best[lane] = best;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
        if lane < width {
            group_best[lane] = minimum_live(group_best[lane], group_best[lane + width]);
        }
        workgroupBarrier();
    }
    // Finish every lane's reads of the current candidate keys before the
    // transition modifies edge or vertex records used for comparisons.
    storageBarrier();
    try_fan(group_best[0], lane);
}

fn advance_selected(best: u32, track_dirty_edges: bool) {
 // Rejected candidates change their queue membership without changing any
 // surviving edge score. Leave an empty dirty list for the next dispatch.
 if track_dirty_edges { marks[arrayLength(&marks) - 1u] &= 0xffffu; }
 if(best==NIL){state[11]+=state[10];state[10]=0u;state[0]=1u;return;}
 note_current(best);
 let low=edges[best].x;let high=edges[best].y;let placed=rec[best].placed;
 let epoch=state[12]+1u;state[12]=epoch;state[14]=0u;
 let left=collect_faces(low,epoch,0u);let affected=collect_faces(high,epoch,left);
 var sharedNeighbors=0u;
 var opp=vec2<u32>(NIL);var cf=0u;
 for(var j=0u;j<affected;j++){let i=affected_face(j);
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(!a && !b){continue;}
  let flag=select(0u,1u,a)|select(0u,2u,b);
  for(var h=0u;h<3u;h++){let v=f[h];let acquired_both=tag_vertex(v,flag,epoch);if acquired_both&&v!=low&&v!=high{sharedNeighbors++;}}
  if(a && b){if(cf<2u){for(var h=0u;h<3u;h++){if(f[h]!=low && f[h]!=high){opp=select(opp,vec2<u32>(f[h]),vec2<u32>(0u,1u)==vec2<u32>(cf));}}} cf++;}
 }
 if(cf!=2u || opp.x==opp.y){state[0]=2u;return;}

 if(sharedNeighbors!=2u){edges[best].z=3u;state[3]++;return;}
 var duplicate=0u;
 for(var j=0u;j<affected;j++){let i=affected_face(j);
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(a==b){continue;}
  let d=geom(f,low,high,bitcast<vec3<f32>>(placed.xyz));
  if(d==3u){state[0]=3u;state[6]=i;state[7]=best;return;}
  if(d==1u){edges[best].z=3u;state[2]++;return;}
  if(has(f,opp.x)&&has(f,opp.y)){duplicate++;}
 }
 if(duplicate>1u){edges[best].z=3u;state[4]++;return;}
 let dirty_count=collect_edges(low,high,epoch);
 // Each accepted edge of a closed manifold removes two source faces. Keep
 // their original order and never reorder surviving triangles.
 let rank=state[1];let trace=16u+8u*rank;state[trace+4u]=rec[best].parameter.x;state[trace+5u]=rec[best].parameter.y;state[trace+6u]=rec[best].cost.x;state[trace+7u]=rec[best].cost.y;state[trace]=low;state[trace+1u]=high;var killed=0u;
 for(var j=0u;j<affected;j++){let i=affected_face(j);
   var f=faces[i].xyz;if(f.x==NIL){continue;}
   if(has(f,high)){
    if(has(f,low)){state[trace+2u+killed]=i;killed++;faces[i].x=NIL;}
    else{faces[i]=vec4<u32>(select(f,vec3<u32>(low),f==vec3<u32>(high)),0);}
   }
 }
 for(var j=0u;j<dirty_count;j++){let i=marks[edge_list()+j];
  let e=edges[i];if(i!=best && (e.z==1u||e.z==2u) && (e.x==low||e.y==low||e.x==high||e.y==high)){save_stale(i);}
 }
 if(state[0]!=0u){return;}
 pos[low]=vec4<u32>(placed.xyz,pos[low].w+1u);pos[high].w=NIL;
 for(var j=0u;j<10u;j++){
  let l=20u*low+2u*j;let h=20u*high+2u*j;let t=f64_add(vec2<u32>(q[l],q[l+1u]),vec2<u32>(q[h],q[h+1u]));
  q[l]=t.x;q[l+1u]=t.y;
 }
 for(var j=0u;j<dirty_count;j++){let i=marks[edge_list()+j];
  var e=edges[i];if(e.z==0u){continue;}

  if(e.x==high||e.y==high){
   let other=select(e.x,e.y,e.x==high);
   if(other==low||other==opp.x||other==opp.y){e.z=0u;}
   else{e=vec4<u32>(min(other,low),max(other,low),1u,0u);}
  }else if(e.x==low||e.y==low||(e.z==3u&&((marks[e.x]>>2u)==epoch||(marks[e.y]>>2u)==epoch))){e.z=1u;}
  if e.z==1u{e.w=rank+1u;}edges[i]=e;
 }
 let a=marks[next_base()+low];marks[next_base()+low]=marks[next_base()+high];marks[next_base()+high]=a;
 // Under the 32,768-face limit there are at most 49,152 distinct edges
 // and 16,384 successful contractions. Both values fit their half-word.
 let dirty_length = select(0u, dirty_count, track_dirty_edges);
 marks[arrayLength(&marks)-1u]=(dirty_length << 16u) | (rank + 1u);
 state[1]=rank+1u;
}
@group(0) @binding(8) var<storage,read_write> packed:array<u32>;
@group(0) @binding(9) var<storage,read_write> indexed:array<u32>;
@compute @workgroup_size(1)
fn compact(){
 if(state[0]!=1u && (state[0]!=0u || state[1]!=cfg.count)){return;}
 if state[0]==0u{count_retired();}
 var n=0u; for(var j=0u;j<cfg.vertices;j++){let a=pos[j];if(a.w==NIL){continue;}
  marks[j]=n;for(var k=0u;k<3u;k++){packed[3u*n+k]=a[k];}n++;
 }
 var t=0u;for(var j=0u;j<cfg.faces;j++){let a=faces[j].xyz;if(a.x==NIL){continue;}
  for(var k=0u;k<3u;k++){indexed[3u*t+k]=marks[a[k]];}t++;
 }
 state[8]=n;state[9]=t;
}
// Each live face has exactly one source corner in each incident representative's
// member list. Each live edge has one such endpoint. The two joint faces and
// the selected edge are the only shared IDs in the two rows of a legal collapse.
// Read a bounded pair of source fans in parallel. If any test is inconclusive,
// the serial transition runs on the untouched state, preserving rejection order.
var<workgroup> fan_rows: array<vec3<u32>, 4>;
var<workgroup> fan_count: u32;
var<workgroup> first_high: u32;
var<workgroup> fan_faces: array<vec4<u32>, 32>;
var<workgroup> live_faces: atomic<u32>;
var<workgroup> joint_faces: atomic<u32>;
var<workgroup> live_edges: atomic<u32>;
var<workgroup> declined: atomic<u32>;
var<workgroup> fan_accepted: u32;

// A closed triangular fan has equally many incident faces and edges. Keep
// their individual source offsets and a shared prefix in the candidate pair.
fn gather_fan(best: u32) -> u32 {
    if best == NIL || (state[2] | state[3] | state[4]) != 0u { return 0u; }
    let endpoints = edges[best].xy;
    var slot = 0u;
    var total = 0u;
    for (var side = 0u; side < 2u; side++) {
        let root = endpoints[side];
        if side == 1u { first_high = total; }
        var member = root;
        loop {
            if slot == 4u { return 0u; }
            let face_row = row_offset_base() + member;
            let edge_row = edge_rows_base() + member;
            let a = marks[face_row];
            let b = marks[edge_row];
            let n = marks[face_row + 1u] - a;
            if n != marks[edge_row + 1u] - b || total + n > 32u { return 0u; }
            fan_rows[slot] = vec3<u32>(entries_base() + a, incident_edges() + b, total);
            slot++;
            total += n;
            member = marks[next_base() + member];
            if member == root { break; }
        }
    }
    // The original path can retire the stale ledger while inserting a key.
    // Use it whenever even the most conservative bound would reach capacity.
    if 16u + 8u * (cfg.count + state[10] + total) > arrayLength(&state) { return 0u; }
    for (var k = slot; k < 4u; k++) { fan_rows[k] = vec3<u32>(32u); }
    return total;
}

fn other_vertex(f: vec3<u32>, low: u32, high: u32) -> u32 {
    return f.x ^ f.y ^ f.z ^ low ^ high;
}

fn try_fan(best: u32, lane: u32) {
    if lane == 0u {
        fan_count = gather_fan(best);
        atomicStore(&live_faces, 0u);
        atomicStore(&joint_faces, 0u);
        atomicStore(&live_edges, 0u);
        atomicStore(&declined, 0u);
    }
    let n = workgroupUniformLoad(&fan_count);
    if n == 0u {
        if lane == 0u { advance_selected(best, true); }
        return;
    }
    let winner = edges[best].xy;
    let low = winner.x;
    let high = winner.y;
    let placed = rec[best].placed.xyz;
    let on_low = lane < first_high;
    let endpoint = select(high, low, on_low);
    let bit = 1u << (lane & 31u);
    var face_id = NIL;
    var face = vec3<u32>(NIL);
    var edge_id = NIL;
    var edge = vec4<u32>(0u);
    if lane < n {
        var row = fan_rows[0];
        for (var j = 1u; j < 4u; j++) {
            if fan_rows[j].z <= lane { row = fan_rows[j]; }
        }
        let offset = lane - row.z;
        face_id = marks[row.x + offset];
        face = faces[face_id].xyz;
        if face.x != NIL {
            if !has(face, endpoint) { atomicStore(&declined, 1u); }
            if has(face, low) && has(face, high) {
                if on_low {
                    atomicOr(&joint_faces, bit);
                    atomicOr(&live_faces, bit);
                }
            } else {
                if geom(face, low, high, bitcast<vec3<f32>>(placed)) != 0u {
                    atomicStore(&declined, 1u);
                }
                atomicOr(&live_faces, bit);
            }
        }
        fan_faces[lane] = vec4<u32>(face, face_id);
        edge_id = marks[row.y + offset];
        edge = edges[edge_id];
        if edge.z != 0u && edge_id != best {
            if edge.z != 1u || (edge.x != endpoint && edge.y != endpoint) {
                atomicStore(&declined, 1u);
            }
            atomicOr(&live_edges, bit);
        }
    }
    workgroupBarrier();
    let joint = atomicLoad(&joint_faces);
    let left = fan_faces[firstTrailingBit(joint) & 31u];
    let right = fan_faces[(31u - countLeadingZeros(joint)) & 31u];
    let a = other_vertex(left.xyz, low, high);
    let b = other_vertex(right.xyz, low, high);
    if lane < n && face.x != NIL && !(has(face, low) && has(face, high)) {
        // A face containing both opposite vertices may duplicate another
        // remapped face. Leave those cases to the original ordered check.
        if has(face, a) && has(face, b) { atomicStore(&declined, 1u); }
        if on_low {
            let u = select(face.x, face.z, face.x == low);
            let v = select(face.y, face.z, face.y == low);
            for (var j = first_high; j < n; j++) {
                let f = fan_faces[j].xyz;
                if f.x == NIL { continue; }
                if (u != a && u != b && has(f, u)) || (v != a && v != b && has(f, v)) {
                    atomicStore(&declined, 1u);
                }
            }
        }
    }
    workgroupBarrier();
    if lane == 0u {
        fan_accepted = u32(countOneBits(joint) == 2u && a != b && atomicLoad(&declined) == 0u);
    }
    // The fallback may change any edge, face or scratch slot examined above.
    storageBarrier();
    if workgroupUniformLoad(&fan_accepted) == 0u {
        if lane == 0u { advance_selected(best, true); }
        return;
    }
    let rank = state[1];
    let prior = state[10];
    let dirty = atomicLoad(&live_edges);
    let trace = 16u + 8u * rank;
    if lane == 0u {
        note_current(best);
        state[trace] = low;
        state[trace + 1u] = high;
        state[trace + 2u] = min(left.w, right.w);
        state[trace + 3u] = max(left.w, right.w);
        state[trace + 4u] = rec[best].parameter.x;
        state[trace + 5u] = rec[best].parameter.y;
        state[trace + 6u] = rec[best].cost.x;
        state[trace + 7u] = rec[best].cost.y;
        let next = marks[next_base() + low];
        marks[next_base() + low] = marks[next_base() + high];
        marks[next_base() + high] = next;
    }
    if lane < n && !on_low && face.x != NIL {
        if has(face, low) { faces[face_id].x = NIL; }
        else { faces[face_id] = vec4<u32>(select(face, vec3<u32>(low), face == vec3<u32>(high)), 0u); }
    }
    if lane < n && (dirty & bit) != 0u {
        let serial = countOneBits(dirty & (bit - 1u));
        let offset = 16u + 8u * (cfg.count + prior + serial);
        let old = rec[edge_id];
        state[offset] = old.cost.x;
        state[offset + 1u] = old.cost.y;
        state[offset + 2u] = old.length.x;
        state[offset + 3u] = old.length.y;
        state[offset + 4u] = edge.x;
        state[offset + 5u] = edge.y;
        state[offset + 6u] = pos[edge.x].w;
        state[offset + 7u] = pos[edge.y].w | ((rank + 1u) << 16u);
        marks[edge_list() + serial] = edge_id;
        if !on_low {
            let other = select(edge.x, edge.y, edge.x == high);
            if other == a || other == b || other == low { edge.z = 0u; }
            else { edge = vec4<u32>(min(other, low), max(other, low), 1u, rank + 1u); }
        } else { edge.w = rank + 1u; }
        edges[edge_id] = edge;
    }
    if lane < 10u {
        let l = 20u * low + 2u * lane;
        let h = 20u * high + 2u * lane;
        let sum = f64_add(vec2<u32>(q[l], q[l + 1u]), vec2<u32>(q[h], q[h + 1u]));
        q[l] = sum.x;
        q[l + 1u] = sum.y;
    }
    // All stale keys use the original endpoint versions.
    storageBarrier();
    if lane == 0u {
        edges[best].z = 0u;
        pos[low] = vec4<u32>(placed, pos[low].w + 1u);
        pos[high].w = NIL;
        state[10] = prior + countOneBits(dirty);
        state[12]++;
        // A legal contraction of a closed fan has exactly two shared
        // neighbours, hence as many distinct touched vertices as live faces.
        state[14] = countOneBits(atomicLoad(&live_faces));
        state[1] = rank + 1u;
        marks[arrayLength(&marks) - 1u] = (countOneBits(dirty) << 16u) | (rank + 1u);
    }
}
