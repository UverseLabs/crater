struct Run { vertices:u32, edges:u32, faces:u32, count:u32 }
struct Record { cost:vec2<u32>, parameter:vec2<u32>, placed:vec4<u32> }

@group(0) @binding(0) var<uniform> cfg:Run;
@group(0) @binding(1) var<storage, read_write> pos:array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> faces:array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> edges:array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> rec:array<Record>;
@group(0) @binding(5) var<storage, read_write> q:array<u32>;
@group(0) @binding(6) var<storage, read_write> state:array<u32>;
@group(0) @binding(7) var<storage, read_write> marks:array<u32>;
const NIL:u32=0xffffffffu;
// For every scored edge these two spare words hold the denominator
// already computed for projection. A rejected edge can use its last word
// for the pending chain until it is rescored and re-enters the tournament.
fn exact_edge_length(edge_id: u32) -> vec2<u32> {
    let edge = edges[edge_id];
    if edge.x == edge.y || edge.y >= arrayLength(&pos) { return vec2<u32>(0u); }
    return vec2<u32>(rec[edge_id].placed.w, edge.w);
}
// Invalidated heap entries still affect the public stale-pop counter. A record
// contains the original sort key, including both endpoint versions.
fn retirement_key(edge: u32) -> array<u32, 8> {
    let endpoints = edges[edge];
    let cost = rec[edge].cost;
    let length = exact_edge_length(edge);
    return array<u32, 8>(cost.x, cost.y, length.x, length.y,
        endpoints.x, endpoints.y, pos[endpoints.x].w, pos[endpoints.y].w);
}

@group(0) @binding(10) var<storage,read_write> boundaries:array<u32>;
struct Scan { stride:u32, source:u32, destination:u32, final_bank:u32 }
@group(0) @binding(11) var<uniform> scan:Scan;

// One complete chronological sort key per accepted rank. The second bank is
// used by the parallel suffix maximum. Both endpoint generations remain u32.
fn boundary(bank:u32,rank:u32)->u32 {
    return 4u + 8u*(bank*(cfg.count+1u)+rank);
}
fn note_current(best: u32) {
    let rank = state[1];
    if best == NIL || state[0] != 0u || rank >= cfg.count { return; }
    if boundaries[0] == 0u {
        let offset = boundary(0u, rank);
        let key = retirement_key(best);
        var replace = state[13] <= rank;
        if !replace {
            for (var j = 0u; j < 8u; j++) {
                let prior = boundaries[offset + j];
                if key[j] != prior { replace = key[j] > prior; break; }
            }
        }
        if replace {
            for (var j = 0u; j < 8u; j++) { boundaries[offset + j] = key[j]; }
        }
    }
    state[13] = rank + 1u;
}
@compute @workgroup_size(1)
fn start_suffix() {
    boundaries[0]=1u;
    boundaries[1]=state[13];
    boundaries[2]=state[0];
    boundaries[3]=scan.final_bank;
}
@compute @workgroup_size(64)
fn suffix_max(@builtin(global_invocation_id) idx:vec3u) {
    let rank=idx.x;
    let n=boundaries[1];
    if rank>=n {return;}
    var chosen=boundary(scan.source,rank);
    if rank+scan.stride<n {
        let rhs=boundary(scan.source,rank+scan.stride);
        for(var j=0u;j<8u;j++){
            let a=boundaries[chosen+j];let b=boundaries[rhs+j];
            if a!=b {
                if b>a {chosen=rhs;}
                break;
            }
        }
    }
    let dst=boundary(scan.destination,rank);
    for(var j=0u;j<8u;j++){boundaries[dst+j]=boundaries[chosen+j];}
}
fn count_stale_entry() {
 if state[11]==0xffffffffu {state[0]=4u;return;}
 state[11]++;
}
fn serialize_stale(edge: u32, header: u32, index: u32) {
    save_prior(edge, header, index, state[1] + 1u);
}
fn save_prior(edge: u32, header: u32, index: u32, rank: u32) {
        let dst=header+2u+9u*index;
        let endpoints=edges[edge];
        let price=rec[edge].cost;
        let length=exact_edge_length(edge);
        state[dst]=rank;
        state[dst+1u]=price.x;state[dst+2u]=price.y;
        state[dst+3u]=length.x;state[dst+4u]=length.y;
        state[dst+5u]=endpoints.x;state[dst+6u]=endpoints.y;
        state[dst+7u]=pos[endpoints.x].w;state[dst+8u]=pos[endpoints.y].w;
}
fn save_stale(edge:u32) {
    if boundaries[0]==0u {
        // First sweep. Keep the exact CPU sorting key and the first later
        // accepted rank at which this key can affect stale-pop accounting.
        let header=16u+8u*cfg.count;
        if state[header+1u]!=0u {return;}
        let index=state[header];
        let capacity=(arrayLength(&state)-header-2u)/9u;
        if index>=capacity {state[header+1u]=1u;return;}
        serialize_stale(edge, header, index);
        state[header]=index+1u;
        return;
    }
    // Exhausting the live candidates finishes popping every retired key.
    if boundaries[2]==1u {count_stale_entry();return;}
    let next=state[1]+1u;
    if next>=boundaries[1] {return;}
    let limit=boundary(boundaries[3],next);
    let key = retirement_key(edge);
    for(var j=0u;j<8u;j++){
        let old=key[j];let future=boundaries[limit+j];
        if old!=future {
            if old<future {count_stale_entry();}
            return;
        }
    }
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
   var j=n;let base=affected_base();
   loop{if j==0u||marks[base+j-1u]<=face{break;}marks[base+j]=marks[base+j-1u];j--;}
   marks[base+j]=face;n++;
  }
  v=marks[next_base()+v];if v==rep{break;}
 }
 return n;
}
fn tag_vertex(v:u32,flags:u32,epoch:u32)->bool{
 let prior=marks[v];let bits=select(0u,prior&3u,(prior>>2u)==epoch);
 let combined=bits|flags;marks[v]=(epoch<<2u)|combined;
 return bits!=3u&&combined==3u;
}
// The last words describe disjoint source incidence, working arrays and
// indirect arguments. Offsets refer to words in the same storage binding.
fn region(id:u32)->u32 {
    return boundaries[arrayLength(&boundaries)-18u+id];
}

var<workgroup> dirty_epoch: u32;
fn dirty_group(edge:u32) {
    let epoch = dirty_epoch;
    let group=edge/64u;
    let tag=region(5u)+group;
    if boundaries[tag]==epoch {return;}
    boundaries[tag]=epoch;
    let header=region(7u);
    let count=boundaries[header];
    boundaries[region(6u)+count]=group;
    boundaries[header]=count+1u;
    var parent=group/64u;
    for(var level=0u;level<2u;level++){
        let mark=region(8u+level)+parent;
        if boundaries[mark]==epoch {break;}
        boundaries[mark]=epoch;
        let args=region(15u+level);
        let end=boundaries[args];
        boundaries[region(10u+level)+end]=parent;
        boundaries[args]=end+1u;
        parent/=64u;
    }
}

// Every surviving edge is anchored to its two source vertices. Contractions
// merge circular member lists. Visiting all members therefore also covers
// edges whose current endpoints have moved through multiple contractions.
fn visit_edge_row(rep:u32, epoch:u32, first:u32)->u32 {
    let vertex_tag=region(2u)+rep;
    if boundaries[vertex_tag]==epoch {return first;}
    boundaries[vertex_tag]=epoch;
    var n=first;
    var v=rep;
    loop {
        let offsets=region(0u)+v;
        for(var j=boundaries[offsets];j<boundaries[offsets+1u];j++){
            let edge=boundaries[region(1u)+j];
            let tag=region(3u)+edge;
            if boundaries[tag]==epoch {continue;}
            boundaries[tag]=epoch;
            boundaries[region(4u)+n]=edge;
            n++;
        }
        v=marks[next_base()+v];
        if v==rep {break;}
    }
    return n;
}

// The only edges outside the two endpoint rows that can re-enter the
// tournament are earlier rejections touching this fan. Link those edges
// through their unused fourth word. The reserved final layout word holds
// a one-based head. A long list or a second sweep uses the full row scan.
fn reject(edge: u32, epoch: u32) {
    let slot = arrayLength(&boundaries) - 1u;
    if boundaries[0] == 0u && boundaries[slot] != NIL {
        // Reserve a non-epoch tag on each endpoint. Only visiting an
        // endpoint during the ordered fallback can replace this tag,
        // and that visit also retries all pending edges touching it.
        let endpoints = edges[edge].xy;
        boundaries[region(2u) + endpoints.x] = NIL;
        boundaries[region(2u) + endpoints.y] = NIL;
        edges[edge].w = boundaries[slot];
        boundaries[slot] = edge + 1u;
    }
    edges[edge].z = 3u;
    dirty_group(edge);
}

fn touched_edges(low: u32, high: u32, affected: u32, epoch: u32) -> u32 {
    var touched = 0u;
    let slot = arrayLength(&boundaries) - 1u;
    if boundaries[0] == 0u && boundaries[slot] != NIL {
        touched = visit_edge_row(low, epoch, touched);
        touched = visit_edge_row(high, epoch, touched);
        var cursor = boundaries[slot];
        var pending = 0u;
        var inspected = 0u;
        loop {
            if cursor == 0u {
                boundaries[slot] = pending;
                return touched;
            }
            if inspected == 64u {
                // Fall through to the full scan. The epoch tags already
                // exclude the two endpoint rows and any appended retries.
                boundaries[slot] = NIL;
                break;
            }
            let index = cursor - 1u;
            let edge = edges[index];
            cursor = edge.w;
            inspected++;
            if (marks[edge.x] >> 2u) != epoch && (marks[edge.y] >> 2u) != epoch {
                edges[index].w = pending;
                pending = index + 1u;
                continue;
            }
            edges[index].w = 0u;
            let tag = region(3u) + index;
            if boundaries[tag] != epoch {
                boundaries[tag] = epoch;
                boundaries[region(4u) + touched] = index;
                touched++;
            }
        }
    }
    for (var j = 0u; j < affected; j++) {
        let corners = faces[marks[affected_base() + j]].xyz;
        for (var h = 0u; h < 3u; h++) {
            touched = visit_edge_row(corners[h], epoch, touched);
        }
    }
    return touched;
}


// Preserve the ordered face checks, then distribute the independent old keys
// across lanes. The workgroup is the sole owner of this transition.
var<workgroup> decision: vec4<u32>;
var<workgroup> visited_count: u32;
var<workgroup> parallel_keys: u32;
var<workgroup> retiring: atomic<u32>;

var<workgroup> overwritten: u32;
fn prepare_transition() -> u32 {
 if(state[0]!=0u || state[1]>=cfg.count){return 0u;}
 let best=boundaries[region(14u)];
 if(best==NIL){state[0]=1u;return 0u;}
 let low=edges[best].x;let high=edges[best].y;let placed=rec[best].placed;
 // Two low bits of each vertex tag store the membership flags.
 if state[12]>=0x3fffffffu {state[0]=4u;return 0u;}
 let epoch=state[12]+1u;state[12]=epoch;
 let left=collect_faces(low,epoch,0u);let affected=collect_faces(high,epoch,left);
 // A dense fallback can use the entire face scratch. Continue unchanged
 // and disable all speculative reads after it first reaches the upper tail.
 if affected_base() + affected + STRIP * LINES > arrayLength(&marks) { overwritten = 1u; }
 var sharedNeighbors=0u;
 var opp=vec2<u32>(NIL);var cf=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(!a && !b){continue;}
  let flag=select(0u,1u,a)|select(0u,2u,b);
  for(var h=0u;h<3u;h++){let v=f[h];let acquired_both=tag_vertex(v,flag,epoch);if acquired_both&&v!=low&&v!=high{sharedNeighbors++;}}
  if(a && b){if(cf<2u){for(var h=0u;h<3u;h++){if(f[h]!=low && f[h]!=high){opp[cf]=f[h];}}} cf++;}
 }
 if(cf!=2u || opp.x==opp.y){state[0]=2u;return 0u;}

 if(sharedNeighbors!=2u){reject(best,epoch);state[3]++;return 0u;}
 var duplicate=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(a==b){continue;}
  var d = geom(f, low, high, bitcast<vec3<f32>>(placed.xyz));
  if d == 3u {
      d = refine_geometry(f, low, high, placed.xyz);
  }
  if(d==3u){state[0]=3u;state[6]=i;state[7]=best;return 0u;}
  if(d==1u){reject(best,epoch);state[2]++;return 0u;}
  if(has(f,opp.x)&&has(f,opp.y)){duplicate++;}
 }
 if(duplicate>1u){reject(best,epoch);state[4]++;return 0u;}
 // Each accepted edge of a closed manifold removes two source faces. Keep
 // their original order and never reorder surviving triangles.
 let touched=touched_edges(low,high,affected,epoch);
 decision = vec4<u32>(best, affected, opp);
 return touched;
}

fn merge_coefficient(low: u32, high: u32, index: u32) {
    let l = 20u * low + 2u * index;
    let h = 20u * high + 2u * index;
    let t = f64_add(vec2<u32>(q[l], q[l + 1u]), vec2<u32>(q[h], q[h + 1u]));
    q[l] = t.x;
    q[l + 1u] = t.y;
}

fn commit_transition(touched: u32, parallel: bool) {
 let best=decision.x;
 let affected=decision.y;
 let opp=decision.zw;
 let low=edges[best].x;let high=edges[best].y;let placed=rec[best].placed;
 let epoch=state[12];
 let rank=state[1];let trace=16u+8u*rank;state[trace+4u]=rec[best].parameter.x;state[trace+5u]=rec[best].parameter.y;state[trace+6u]=rec[best].cost.x;state[trace+7u]=rec[best].cost.y;state[trace]=low;state[trace+1u]=high;var killed=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
   var f=faces[i].xyz;if(f.x==NIL){continue;}
   if(has(f,high)){
    if(has(f,low)){state[trace+2u+killed]=i;killed++;faces[i].x=NIL;}
    else{faces[i]=vec4<u32>(select(f,vec3<u32>(low),f==vec3<u32>(high)),0);}
   }
 }
 if !parallel {
 for(var j=0u;j<touched;j++){
  let i=boundaries[region(4u)+j];
  let e=edges[i];if(i!=best && (e.z==1u||e.z==2u) && (e.x==low||e.y==low||e.x==high||e.y==high)){save_stale(i);}
 }
 if(state[0]!=0u){return;}
 }
 pos[low]=vec4<u32>(placed.xyz,pos[low].w+1u);pos[high].w=NIL;
 if !parallel {
    for (var j = 0u; j < 10u; j++) { merge_coefficient(low, high, j); }
 }
 for(var j=0u;j<touched;j++){
  let i=boundaries[region(4u)+j];
  var e=edges[i];if(e.z==0u){continue;}
  let prior=e;
  if(e.x==high||e.y==high){
   let other=select(e.x,e.y,e.x==high);
   if(other==low||other==opp.x||other==opp.y){e.z=0u;}
   else{e=vec4<u32>(min(other,low),max(other,low),1u,0u);}
  }else if(e.x==low||e.y==low||(e.z==3u&&((marks[e.x]>>2u)==epoch||(marks[e.y]>>2u)==epoch))){e.z=1u;}
  if any(prior!=e){edges[i]=e;dirty_group(i);}
 }
 let a=marks[next_base()+low];marks[next_base()+low]=marks[next_base()+high];marks[next_base()+high]=a;
 if boundaries[0] == 0u { q[20u * marks[next_base() + low]] = 0u; }
 state[1]=rank+1u;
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
var<workgroup> fan_edges: array<u32, 32>;
var<workgroup> joint_faces: atomic<u32>;
var<workgroup> live_edges: atomic<u32>;
var<workgroup> declined: atomic<u32>;
var<workgroup> fan_accepted: u32;

// A closed triangular fan has equally many incident faces and edges. Keep
// their individual source offsets and a shared prefix in the candidate pair.
// A dead member's quadrics are no longer used. Cache the current face and
// edge IDs of its live representative there. Contractions elsewhere can
// only retire these IDs or move their other endpoint. The list stays a
// superset until this representative is selected again. Original source
// rows remain intact for the complete ordered fallback and replay.
const SAVED: u32 = 0x80000000u;
var<workgroup> row_split: array<u32, 2>;
var<workgroup> cache_faces: atomic<u32>;
var<workgroup> cache_edges: atomic<u32>;
fn read_face(base: u32, offset: u32) -> u32 {
    if (base & SAVED) != 0u { return q[(base ^ SAVED) + offset]; }
    return marks[base + offset];
}
fn read_edge(base: u32, offset: u32) -> u32 {
    if (base & SAVED) != 0u { return q[(base ^ SAVED) + offset]; }
    return boundaries[base + offset];
}
fn before_slot(slot: u32) -> u32 {
    if slot >= 32u { return NIL; }
    return (1u << slot) - 1u;
}
// Splicing two circular member lists places the surviving sources in
// low-first, high-rest, high-first, low-rest order. Keep that exact order
// for retirement keys even though the active rows have been compacted.
fn retained_order(mask: u32, lane: u32) -> u32 {
    let first = before_slot(row_split[0]);
    let low = before_slot(first_high);
    let rest = ~before_slot(row_split[1]);
    let prior = before_slot(lane);
    var bits = prior;
    if lane >= row_split[0] {
        if lane < first_high { bits |= ~low; }
        else if lane < row_split[1] { bits = first | rest | (prior & ~low); }
        else { bits = first | (prior & rest); }
    }
    return countOneBits(bits & mask);
}


fn gather_fan(best: u32) -> u32 {
    if best == NIL || state[0] != 0u || state[1] >= cfg.count { return 0u; }
    if state[12] >= 0x3fffffffu || boundaries[0] != 0u { return 0u; }
    // An overflowed list needs the original complete scan. Otherwise
    // the local face test below detects retries incident to either fan.
    if boundaries[arrayLength(&boundaries) - 1u] == NIL { return 0u; }
    let endpoints = edges[best].xy;
    var slot = 0u;
    var total = 0u;
    for (var side = 0u; side < 2u; side++) {
        let root = endpoints[side];
        if side == 1u { first_high = total; }
        let head = marks[next_base() + root];
        if head != root {
            let base = 20u * head;
            let n = q[base];
            if n != 0u {
                if slot == 4u || total + n > 32u { return 0u; }
                row_split[side] = total + q[base + 1u];
                fan_rows[slot] = vec3<u32>(SAVED | (base + 2u), SAVED | (base + 11u), total);
                slot++;
                total += n;
                continue;
            }
        }
        var member = root;
        loop {
            if slot == 4u { return 0u; }
            let face_row = row_offset_base() + member;
            let edge_row = region(0u) + member;
            let a = marks[face_row];
            let b = boundaries[edge_row];
            let n = marks[face_row + 1u] - a;
            if n != boundaries[edge_row + 1u] - b || total + n > 32u { return 0u; }
            if member == root { row_split[side] = total + n; }
            fan_rows[slot] = vec3<u32>(entries_base() + a, region(1u) + b, total);
            slot++;
            total += n;
            member = marks[next_base() + member];
            if member == root { break; }
        }
    }
    let history = 16u + 8u * cfg.count;
    let capacity = (arrayLength(&state) - history - 2u) / 9u;
    if state[history + 1u] != 0u || state[history] + total > capacity { return 0u; }
    for (var k = slot; k < 4u; k++) { fan_rows[k] = vec3<u32>(32u); }
    return total;
}

fn other_vertex(f: vec3<u32>, low: u32, high: u32) -> u32 {
    return f.x ^ f.y ^ f.z ^ low ^ high;
}

var<workgroup> need_refresh: atomic<u32>;
var<workgroup> refresh_required: u32;
fn try_fan(best: u32, lane: u32, prediction: u32) {
    if lane == 0u {
        note_current(best);
        fan_accepted = 0u;
        fan_count = gather_fan(best);
        atomicStore(&joint_faces, 0u);
        atomicStore(&cache_faces, 0u);
        atomicStore(&cache_edges, 0u);
        atomicStore(&live_edges, 0u);
        atomicStore(&declined, 0u);
    }
    let n = workgroupUniformLoad(&fan_count);
    if n == 0u {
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
        face_id = read_face(row.x, offset);
        face = faces[face_id].xyz;
        if face.x != NIL {
            if !has(face, endpoint) { atomicStore(&declined, 1u); }
            if boundaries[arrayLength(&boundaries) - 1u] != 0u {
                // Every retry the ordered scan would visit has a tagged
                // endpoint on a live face. A stale tag is conservative.
                let tags = region(2u);
                if boundaries[tags + face.x] == NIL || boundaries[tags + face.y] == NIL
                    || boundaries[tags + face.z] == NIL {
                    atomicStore(&declined, 1u);
                }
            }
            if has(face, low) && has(face, high) {
                if on_low {
                    atomicOr(&joint_faces, bit);
                }
            } else {
                atomicOr(&cache_faces, bit);
                if geom(face, low, high, bitcast<vec3<f32>>(placed)) != 0u {
                    atomicStore(&declined, 1u);
                }
            }
        }
        fan_faces[lane] = vec4<u32>(face, face_id);
        edge_id = read_edge(row.y, offset);
        edge = edges[edge_id];
        if edge.z != 0u && edge_id != best {
            if edge.z != 2u || (edge.x != endpoint && edge.y != endpoint) {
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
        return;
    }
    let rank = state[1];
    let history = 16u + 8u * cfg.count;
    let prior = state[history];
    let dirty = atomicLoad(&live_edges);
    let trace = 16u + 8u * rank;
    if lane == 0u {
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
        serialize_stale(edge_id, history, prior + serial);
        fan_edges[lane] = edge_id;
        if !on_low {
            let other = select(edge.x, edge.y, edge.x == high);
            if other == a || other == b || other == low { edge.z = 0u; }
            else { edge = vec4<u32>(min(other, low), max(other, low), 1u, 0u); }
        } else { edge.z = 1u; }
        if edge.z != 0u { atomicOr(&cache_edges, bit); }
        let next_edge = install_sample(prediction, serial, edge_id, edge);
        if next_edge.z == 1u { atomicStore(&need_refresh, 1u); }
        edges[edge_id] = next_edge;
    }
    if lane < 10u {
        if prediction == NIL {
            merge_coefficient(low, high, lane);
        } else {
            // The endpoint versions were checked before this transition.
            let dst = 20u * low + 2u * lane;
            let src = prediction + 5u + 2u * lane;
            q[dst] = marks[src];
            q[dst + 1u] = marks[src + 1u];
        }
    }
    storageBarrier();
    workgroupBarrier();
    let saved = 20u * marks[next_base() + low];
    let keep = atomicLoad(&cache_edges);
    let live = atomicLoad(&cache_faces);
    let number = countOneBits(keep);
    let ready = number <= 9u && number == countOneBits(live);
    if lane == 0u {
        q[saved] = select(0u, number, ready);
        q[saved + 1u] = countOneBits(keep & before_slot(row_split[0]));
    }
    if ready && lane < n {
        if (live & bit) != 0u { q[saved + 2u + countOneBits(live & (bit - 1u))] = face_id; }
        if (keep & bit) != 0u { q[saved + 11u + retained_order(keep, lane)] = edge_id; }
    }
    if lane == 0u {
        let epoch = state[12] + 1u;
        dirty_group(best);
        var remaining = dirty;
        while remaining != 0u {
            dirty_group(fan_edges[firstTrailingBit(remaining)]);
            remaining &= remaining - 1u;
        }
        edges[best].z = 0u;
        pos[low] = vec4<u32>(placed, pos[low].w + 1u);
        pos[high].w = NIL;
        state[history] = prior + countOneBits(dirty);
        state[12] = epoch;
        state[1] = rank + 1u;
    }
}

fn advance_one(lane: u32, prediction: u32) {
    try_fan(boundaries[region(14u)], lane, prediction);
    if workgroupUniformLoad(&fan_accepted) != 0u { return; }
    let header = 16u + 8u * cfg.count;
    if lane == 0u {
        atomicStore(&need_refresh, 1u);
        visited_count = prepare_transition();
        let capacity = (arrayLength(&state) - header - 2u) / 9u;
        parallel_keys = u32(visited_count <= 32u && boundaries[0] == 0u
            && state[header + 1u] == 0u && state[header] + visited_count <= capacity);
        atomicStore(&retiring, 0u);
    }
    storageBarrier();
    let visited = workgroupUniformLoad(&visited_count);
    if visited == 0u { return; }
    let ready = workgroupUniformLoad(&parallel_keys) != 0u;
    if ready {
        let pair = edges[decision.x].xy;
        let bit = 1u << (lane & 31u);
        var index = NIL;
        if lane < visited {
            let id = boundaries[region(4u) + lane];
            let e = edges[id];
            if id != decision.x && (e.z == 1u || e.z == 2u)
                && (e.x == pair.x || e.y == pair.x || e.x == pair.y || e.y == pair.y) {
                index = id;
                atomicOr(&retiring, bit);
            }
        }
        workgroupBarrier();
        let mask = atomicLoad(&retiring);
        if index != NIL {
            let prior = countOneBits(mask & (bit - 1u));
            serialize_stale(index, header, state[header] + prior);
        }
        if lane < 10u { merge_coefficient(pair.x, pair.y, lane); }
        // All readers of old endpoint coordinates and generations finish
        // before lane zero updates the mesh and the chronological cursor.
        storageBarrier();
        if lane == 0u { state[header] += countOneBits(mask); }
    }
    if lane == 0u { commit_transition(visited, ready); }
}
@group(0) @binding(8) var<storage,read_write> packed:array<u32>;
@group(0) @binding(9) var<storage,read_write> indexed:array<u32>;
@group(0) @binding(12) var<storage,read_write> remap:array<u32>;
fn vblocks()->u32 {return (cfg.vertices+255u)/256u;}
fn fblocks()->u32 {return (cfg.faces+255u)/256u;}
fn vb()->u32 {return cfg.vertices+cfg.faces;}
fn fb()->u32 {return vb()+vblocks();}
fn complete_run()->bool {return state[0]==1u || (state[0]==0u && state[1]==cfg.count);}
@compute @workgroup_size(64)
fn compact_blocks(@builtin(global_invocation_id) gid:vec3u) {
 if !complete_run(){return;}
 let block=gid.x;let start=256u*block;
 if block<vblocks(){
  var n=0u;for(var i=start;i<min(start+256u,cfg.vertices);i++){remap[i]=n;n+=select(0u,1u,pos[i].w!=NIL);}
  remap[vb()+block]=n;
 }
 if block<fblocks(){
  var n=0u;for(var i=start;i<min(start+256u,cfg.faces);i++){remap[cfg.vertices+i]=n;n+=select(0u,1u,faces[i].x!=NIL);}
  remap[fb()+block]=n;
 }
}
@compute @workgroup_size(1)
fn compact_offsets(){
 if !complete_run(){return;}
 var n=0u;for(var i=0u;i<vblocks();i++){let k=vb()+i;let count=remap[k];remap[k]=n;n+=count;}
 state[8]=n;n=0u;
 for(var i=0u;i<fblocks();i++){let k=fb()+i;let count=remap[k];remap[k]=n;n+=count;}
 state[9]=n;
}
fn destination(id:u32)->u32{return remap[id]+remap[vb()+id/256u];}
@compute @workgroup_size(64)
fn compact_emit(@builtin(global_invocation_id) gid:vec3u){
 if !complete_run(){return;}
 let i=gid.x;
 if i<cfg.vertices && pos[i].w!=NIL {
  let base=3u*destination(i);
  for(var k=0u;k<3u;k++){packed[base+k]=pos[i][k];}
 }
 if i<cfg.faces && faces[i].x!=NIL {
  let base=3u*(remap[cfg.vertices+i]+remap[fb()+i/256u]);
  for(var k=0u;k<3u;k++){indexed[base+k]=destination(faces[i][k]);}
 }
}

const F64_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const F64_1E_30: vec2<u32> = vec2<u32>(0x39B4484Bu, 0xFEEBC2A0u);
const F64_1E_12: vec2<u32> = vec2<u32>(0x3D719799u, 0x812DEA11u);
// "Not computed": the CPU scores this edge itself. Also marks a coordinate
// whose f32 rounding is not finite (no arithmetic result has this pattern).
const F64_NONE: vec2<u32> = vec2<u32>(0x7FF80000u, 0u);

fn f64_is_neg(a: vec2<u32>) -> bool {
    return (a.x >> 31u) == 1u;
}

fn smaller_signed(a:vec2<u32>,b:vec2<u32>)->bool{
 if (a.x>>31u)!=(b.x>>31u){return (a.x>>31u)==1u;}
 if (a.x>>31u)==1u{return u64_lt(b,a);}
 return u64_lt(a,b);
}

fn segment_clamp(x: vec2<u32>) -> vec2<u32> {
    if f64_is_neg(x) && !u64_is_zero(f64_magnitude(x)) { return F64_ZERO; }
    let one = vec2<u32>(0x3ff00000u, 0u);
    if !f64_is_neg(x) && u64_lt(one, x) { return one; }
    return x;
}
fn round_position_value(x: vec2<u32>) -> vec2<u32> {
    let bits = f32_bits_from_f64(x);
    if ((bits >> 23u) & 0xffu) == 0xffu { return F64_NONE; }
    return f64_from_f32_bits(bits);
}
// Independent terms use the same arithmetic instructions on successive
// rounds. Each ten-term sum remains left-associated in CPU field order.
// A single add, product and quotient site keep driver compilation bounded.
const POINT: u32 = 10u;      // start, end, midpoint, rounded midpoint, stationary point
const VECTOR: u32 = 25u;
const SQUARE: u32 = 28u;
const MOMENT: u32 = 31u;
const TERM: u32 = 34u;
const SCORE: u32 = 74u;
const DELTA: u32 = 79u;
const LENGTH: u32 = 83u;
const MID_T: u32 = 84u;
const STATIONARY: u32 = 85u;
const INNER_T: u32 = 86u;
const WEIGHT: u32 = 87u;
var<workgroup> work: array<array<vec2<u32>, 97>, 8>;
var<workgroup> decisions: array<u32, 8>;

const COPY_VALUE: u32 = 0u;
const ADD_VALUE: u32 = 1u;
const PRODUCT_VALUE: u32 = 2u;
const RATIO_VALUE: u32 = 3u;
const TWO: vec2<u32> = vec2<u32>(0x40000000u, 0u);
const FOUR: vec2<u32> = vec2<u32>(0x40100000u, 0u);

fn qem_sum(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let exact = f64_add_normal(a, b);
    if exact.ok { return exact.value; }
    return f64_add(a, b);
}

// Four radix-2^15 digits suffice for a normal 53-bit significand.
// Each column plus its carry fits in a u32. With B=32768, even four full
// products plus a carry below 4*B give a sum below 4*B^2=2^32.
fn qem_product(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ea = (a.x >> 20u) & 2047u;
    let eb = (b.x >> 20u) & 2047u;
    let es = ea + eb;
    let sign = (a.x ^ b.x) & 0x80000000u;
    if u64_is_zero(f64_magnitude(a)) || u64_is_zero(f64_magnitude(b)) {
        return vec2<u32>(sign, 0u);
    }
    if ea == 0u || eb == 0u || ea == 2047u || eb == 2047u || es < 1024u || es > 3067u {
        return f64_mul(a, b);
    }
    let mask = 32767u;
    let a0 = a.y & mask;
    let a1 = (a.y >> 15u) & mask;
    let a2 = ((a.y >> 30u) | (a.x << 2u)) & mask;
    let a3 = ((a.x >> 13u) & 127u) | 128u;
    let b0 = b.y & mask;
    let b1 = (b.y >> 15u) & mask;
    let b2 = ((b.y >> 30u) | (b.x << 2u)) & mask;
    let b3 = ((b.x >> 13u) & 127u) | 128u;
    let c0 = a0 * b0;
    let c1 = a0 * b1 + a1 * b0 + (c0 >> 15u);
    let c2 = a0 * b2 + a1 * b1 + a2 * b0 + (c1 >> 15u);
    let c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + (c2 >> 15u);
    let c4 = a1 * b3 + a2 * b2 + a3 * b1 + (c3 >> 15u);
    let c5 = a2 * b3 + a3 * b2 + (c4 >> 15u);
    let c6 = a3 * b3 + (c5 >> 15u);

    // The exact product's leading bit is 104 or 105. Keep 53 bits and
    // round once to nearest, ties to even, with the full discarded tail.
    let extra = c6 >> 15u;
    let drop = 7u + extra;
    let lo = ((c3 & mask) >> drop) | ((c4 & mask) << (15u - drop)) | (c5 << (30u - drop));
    let hi = ((c5 & mask) >> (2u + drop)) | (c6 << (13u - drop));
    let half = 1u << (drop - 1u);
    let tail = c3 & (2u * half - 1u);
    let sticky = ((c0 | c1 | c2) & mask) != 0u;
    let up = (tail > half) | ((tail == half) & (sticky | ((lo & 1u) != 0u)));
    let rounded = lo + u32(up);
    let high = hi + u32(up & (rounded == 0u));
    // The hidden leading bit contributes the final one in the exponent.
    return vec2<u32>(sign | (((es - 1024u + extra) << 20u) + high), rounded);
}

// One quotient specialized for a clamped coordinate. For other exponents
// retain the general path, including negative zero underflow.
fn clamped_parameter(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let x = f64_decode(a);
    let y = f64_decode(b);
    var exponent = x.e - y.e;
    if x.m.x < 0x100000u || y.m.x < 0x100000u || exponent < -1021 {
        let raw = f64_div(a, b);
        return segment_clamp(raw);
    }
    if x.neg != y.neg { return F64_ZERO; }
    if exponent > 0 || (exponent == 0 && !u64_lt(x.m, y.m)) {
        return vec2<u32>(0x3ff00000u, 0u);
    }
    var r = x.m;
    if u64_lt(r, y.m) {
        r = u64_add(r, r);
        exponent--;
    }
    r = u64_sub(r, y.m);
    var q = vec2<u32>(0u, 1u);
    for (var i = 0u; i < 3u; i++) {
        // Three base-2^18 digits give 54 fraction bits. Each estimate
        // is checked against the top 13 bits of the exact operands.
        // Both products are <2^31. With T=2^40, the full difference
        // differs from T times the truncated difference by <2^18 T.
        // The check therefore bounds its magnitude by 3*2^58, so the
        // low 64 bits give the complete signed remainder.
        var digit = u32(clamp(f32(r.x) * 262144.0 / f32(y.m.x), 0.0, 262143.0));
        let numerator = (r.x >> 8u) << 18u;
        let denom = y.m.x >> 8u;
        let trial = digit * denom;
        if max(numerator, trial) - min(numerator, trial) > 524288u {
            digit = min(numerator / denom, 262143u);
        }
        // The middle partial sum fits in 32 bits even with a carry.
        let low = digit * (y.m.y & 16383u);
        let mid = digit * ((y.m.y >> 14u) & 16383u) + (low >> 14u);
        let high = digit * (y.m.y >> 28u) + (mid >> 14u);
        let product = vec2<u32>(digit * y.m.x + (high >> 4u), digit * y.m.y);
        r = u64_sub(vec2<u32>((r.x << 18u) | (r.y >> 14u), r.y << 18u), product);
        while (r.x & 0x80000000u) != 0u {
            digit--;
            r = u64_add(r, y.m);
        }
        while !u64_lt(r, y.m) {
            digit++;
            r = u64_sub(r, y.m);
        }
        q = vec2<u32>((q.x << 18u) | (q.y >> 14u), (q.y << 18u) | digit);
    }
    let lo = (q.x << 30u) | (q.y >> 2u);
    let up = ((q.y & 2u) != 0u) && ((q.y & 5u) != 0u || !u64_is_zero(r));
    let high = (u32(exponent + 1022) << 20u) + (q.x >> 2u);
    return u64_add(vec2<u32>(high, lo), vec2<u32>(0u, u32(up)));
}

fn score_round(pair: vec2<u32>, phase: u32, lane: u32, slot: u32, speculative: u32) {
    var dst = NIL;
    var op = COPY_VALUE;
    var a = F64_ZERO;
    var b = F64_ZERO;
    var round_position = false;
    var clamp_score = false;
    var additions = 1u;
    if phase == 0u {
        if lane < 10u {
            let l = 20u * pair.x + 2u * lane;
            let h = 20u * pair.y + 2u * lane;
            a = vec2<u32>(q[l], q[l + 1u]);
            b = vec2<u32>(q[h], q[h + 1u]);
            if speculative != NIL {
                let offset = speculative + 5u + 2u * lane;
                let merged = vec2<u32>(marks[offset], marks[offset + 1u]);
                if pair.x == marks[speculative + 1u] { a = merged; } else { b = merged; }
            }
            dst = lane;
            op = ADD_VALUE;
        } else if lane < 16u {
            let coord = lane - POINT;
            dst = lane;
            let vertex = pair[coord / 3u];
            var bits = pos[vertex][coord % 3u];
            if speculative != NIL && vertex == marks[speculative + 1u] {
                bits = marks[speculative + 25u + coord % 3u];
            }
            a = f64_from_f32_bits(bits);
        }
    } else if phase == 1u {
        if lane < 10u {
            a = work[slot][lane];
            dst = WEIGHT + lane;
            if lane != 0u && lane != 4u && lane != 7u && lane != 9u {
                a = TWO;
                b = work[slot][lane];
                op = PRODUCT_VALUE;
            }
        } else if lane < 13u {
            dst = VECTOR + lane - 10u;
            a = work[slot][lane + 3u];
            b = f64_neg(work[slot][lane]);
            op = ADD_VALUE;
        } else if lane < 16u {
            dst = lane + 3u;
            a = work[slot][lane - 3u];
            b = work[slot][lane];
            op = ADD_VALUE;
        }
    } else if phase == 2u {
        if lane < 3u {
            dst = POINT + 6u + lane;
            a = work[slot][dst];
            b = vec2<u32>(0x3fe00000u, 0u);
            op = PRODUCT_VALUE;
        } else if lane < 6u {
            dst = SQUARE + lane - 3u;
            a = work[slot][VECTOR + lane - 3u];
            b = a;
            op = PRODUCT_VALUE;
        }
    } else if phase == 3u {
        if lane < 3u {
            dst = POINT + 9u + lane;
            a = work[slot][POINT + 6u + lane];
            round_position = true;
        } else if lane == 3u {
            dst = LENGTH;
            a = work[slot][SQUARE];
            b = work[slot][SQUARE + 1u];
            op = ADD_VALUE;
        }
    } else if phase == 4u || phase == 5u || phase == 21u || phase == 22u {
        let initial = phase < 21u;
        let first_pass = phase == 4u || phase == 21u;
        let count = select(10u, 40u, initial);
        if lane < count {
            let term = lane % 10u;
            let base = POINT + select(12u, 3u * (lane / 10u), initial);
            let x = array<u32, 10>(0u, 0u, 0u, 0u, 1u, 1u, 1u, 2u, 2u, 0u);
            let y = array<u32, 10>(0u, 1u, 2u, 0u, 1u, 2u, 0u, 2u, 0u, 0u);
            if first_pass {
                dst = TERM + lane;
                a = work[slot][WEIGHT + term];
                if term != 9u {
                    b = work[slot][base + x[term]];
                    op = PRODUCT_VALUE;
                }
            } else if term != 3u && term != 6u && term != 8u && term != 9u {
                dst = TERM + lane;
                a = work[slot][dst];
                b = work[slot][base + y[term]];
                op = PRODUCT_VALUE;
            }
        } else if lane < count + 3u {
            let axis = lane - count;
            dst = MOMENT + axis;
            if first_pass {
                a = work[slot][POINT + select(12u, 9u, initial) + axis];
                b = f64_neg(work[slot][POINT + axis]);
                op = ADD_VALUE;
            } else {
                a = work[slot][dst];
                b = work[slot][VECTOR + axis];
                op = PRODUCT_VALUE;
            }
        } else if phase == 4u && lane == 43u {
            dst = LENGTH;
            a = work[slot][LENGTH];
            b = work[slot][SQUARE + 2u];
            op = ADD_VALUE;
        }
    } else if phase < 15u || phase >= 23u {
        // Rounds 6..14 and 23..31. Resolve the two physical projections
        // independently while each placement accumulates its score in order.
        let initial = phase < 15u;
        let step = phase - select(23u, 6u, initial);
        if lane < select(1u, 4u, initial) && step == 0u {
            dst = SCORE + select(4u, lane, initial);
            let first = TERM + 10u * lane;
            a = work[slot][select(dst, first, step == 0u)];
            b = work[slot][first + step + 1u];
            op = ADD_VALUE;
            additions = 9u;
            clamp_score = true;
        } else if lane == 4u && (step < 2u || (!initial && step == 2u)) && u64_lt(F64_1E_30, work[slot][LENGTH]) {
            dst = select(INNER_T, MID_T, initial);
            if step == 2u {
                a = work[slot][dst];
                b = work[slot][LENGTH];
                op = RATIO_VALUE;
            } else {
                a = work[slot][select(dst, MOMENT, step == 0u)];
                b = work[slot][MOMENT + step + 1u];
                op = ADD_VALUE;
            }
        }
    } else if phase == 15u {
        if lane == 0u {
            decisions[slot] = select(1u, 0u, u64_is_zero(work[slot][SCORE]) && !f64_is_neg(work[slot][9u]));
            dst = DELTA;
            a = work[slot][SCORE];
            b = work[slot][SCORE + 1u];
            op = ADD_VALUE;
        } else if lane < 4u {
            dst = DELTA + lane;
            let factors = array<vec2<u32>, 3>(TWO, vec2<u32>(0x40080000u, 0u), FOUR);
            a = factors[lane - 1u];
            b = work[slot][select(SCORE + 2u, SCORE, lane == 2u)];
            op = PRODUCT_VALUE;
        }
    } else if phase == 16u {
        if lane == 0u {
            dst = DELTA;
            a = work[slot][DELTA];
            b = f64_neg(work[slot][DELTA + 1u]);
            op = ADD_VALUE;
        } else if lane == 1u {
            dst = DELTA + 2u;
            a = work[slot][DELTA + 2u];
            b = work[slot][SCORE + 1u];
            op = ADD_VALUE;
        }
    } else if phase == 17u {
        if lane == 0u {
            dst = DELTA;
            a = FOUR;
            b = work[slot][DELTA];
            op = PRODUCT_VALUE;
        } else if lane == 1u {
            dst = DELTA + 2u;
            a = work[slot][DELTA + 2u];
            b = f64_neg(work[slot][DELTA + 3u]);
            op = ADD_VALUE;
        }
    } else if phase == 18u {
        if lane == 0u && decisions[slot] != 0u && u64_lt(F64_1E_30, f64_magnitude(work[slot][DELTA])) {
            decisions[slot] = 3u;
            dst = STATIONARY;
            a = work[slot][DELTA + 2u];
            b = work[slot][DELTA];
            op = RATIO_VALUE;
        } else if lane == 1u && u64_lt(F64_1E_30, work[slot][LENGTH]) {
            // The midpoint dot product was completed in round seven. Its
            // division can share this round with the independent stationary
            // quotient, before either projected parameter is compared.
            dst = MID_T;
            a = work[slot][MID_T];
            b = work[slot][LENGTH];
            op = RATIO_VALUE;
        }
    } else if phase == 19u && lane < 3u {
        dst = POINT + 12u + lane;
        a = work[slot][STATIONARY];
        b = work[slot][VECTOR + lane];
        op = PRODUCT_VALUE;
    } else if phase == 20u && lane < 3u {
        dst = POINT + 12u + lane;
        a = work[slot][POINT + lane];
        b = work[slot][dst];
        op = ADD_VALUE;
        round_position = true;
    }
    if dst != NIL {
        var value = a;
        if op == ADD_VALUE {
            for (var k = 0u; k < additions; k++) {
                if k > 0u { b = work[slot][TERM + 10u * lane + k + 1u]; }
                value = qem_sum(value, b);
            }
        }
        else if op == PRODUCT_VALUE { value = qem_product(a, b); }
        else if op == RATIO_VALUE {
            value = clamped_parameter(a, b);
        }
        if round_position { value = round_position_value(value); }
        if clamp_score { value = select(value, F64_ZERO, f64_is_neg(value)); }
        work[slot][dst] = value;
    }
}

fn point_parameter(point: u32, slot: u32) -> vec2<u32> {
    if !u64_lt(F64_1E_30, work[slot][LENGTH]) { return F64_ZERO; }
    if point == 0u {
        let sign = work[slot][VECTOR].x & work[slot][VECTOR + 1u].x & work[slot][VECTOR + 2u].x;
        return vec2<u32>(0x80000000u & sign, 0u);
    }
    if point == 1u { return vec2<u32>(0x3ff00000u, 0u); }
    return work[slot][select(MID_T, INNER_T, point == 4u)];
}

fn scored_record(slot: u32) -> Record {
    var chosen = POINT;
    var best = work[slot][SCORE];
    var t = point_parameter(0u, slot);
    if decisions[slot] != 0u {
        for (var point = 1u; point <= 4u; point++) {
            if point == 2u || (point == 4u && decisions[slot] != 3u) { continue; }
            let coord = POINT + 3u * point;
            if u64_eq(work[slot][coord], F64_NONE) || u64_eq(work[slot][coord + 1u], F64_NONE)
                || u64_eq(work[slot][coord + 2u], F64_NONE) { continue; }
            let cost = work[slot][SCORE + point];
            let parameter = point_parameter(point, slot);
            if u64_lt(cost, best) || (u64_eq(cost, best) && smaller_signed(parameter, t)) {
                chosen = coord;
                best = cost;
                t = parameter;
            }
        }
    }
    let placed = vec4<u32>(f32_bits_from_f64(work[slot][chosen]),
                           f32_bits_from_f64(work[slot][chosen + 1u]),
                           f32_bits_from_f64(work[slot][chosen + 2u]), work[slot][LENGTH].x);
    return Record(best, t, placed);
}

fn store_candidate(id: u32, slot: u32) {
    rec[id] = scored_record(slot);
    edges[id].w = work[slot][LENGTH].y;
    edges[id].z = 2u;
}

fn round_width(phase: u32) -> u32 {
    if phase == 4u || phase == 5u { return 44u; }
    if phase <= 1u || phase == 21u || phase == 22u { return 16u; }
    return 8u;
}

fn first_candidate(a:u32,b:u32)->u32{
 if a==NIL{return b;}if b==NIL{return a;}
 let ca=rec[a].cost;let cb=rec[b].cost;
 if any(ca!=cb){return select(b,a,u64_lt(ca,cb));}
 let la=exact_edge_length(a);let lb=exact_edge_length(b);if any(la!=lb){return select(b,a,u64_lt(la,lb));}
 let x=edges[a];let y=edges[b];
 if x.x!=y.x{return select(b,a,x.x<y.x);}
 if x.y!=y.y{return select(b,a,x.y<y.y);}
 return min(a,b);
}
// Re-rank only the changed leaves and their ancestors. A distinct node has
// a distinct writer. Finish each level before reading the winners it writes.
var<workgroup> local_minima: array<u32, 64>;
var<workgroup> nodes_in_level: u32;
var<workgroup> score_cursor: atomic<u32>;
var<workgroup> to_score: array<u32, 512>;
var<workgroup> queue_count: u32;
var<workgroup> dirty_ids: array<u32, 8>;
var<workgroup> dirty_pairs: array<vec2<u32>, 8>;
var<workgroup> scheduled: u32;
var<workgroup> phase_state: u32;

fn refresh_records(first: u32, end: u32, lane: u32) {
    if lane == 0u { atomicStore(&score_cursor, 0u); }
    workgroupBarrier();
    for (var i = first; i < end; i++) {
        let group = boundaries[region(6u) + i];
        let id = 64u * group + lane;
        if id >= cfg.edges { continue; }
        let e = edges[id];
        if e.z != 1u { continue; }
        if e.x == e.y {
            rec[id].cost = F64_NONE;
            edges[id].z = 2u;
            continue;
        }
        let dst = atomicAdd(&score_cursor, 1u);
        to_score[dst] = id;
    }
    workgroupBarrier();
    if lane == 0u { queue_count = atomicLoad(&score_cursor); }
    let count = workgroupUniformLoad(&queue_count);
    storageBarrier();
    for (var start = 0u; start < count; start += 8u) {
        let n = min(8u, count - start);
        if lane < n {
            let id = to_score[start + lane];
            dirty_ids[lane] = id;
            dirty_pairs[lane] = edges[id].xy;
        }
        workgroupBarrier();
        for (var phase = 0u; phase < 32u; phase++) {
            let width = round_width(phase);
            for (var item = lane; item < n * width; item += 64u) {
                let slot = item / width;
                if phase < 19u || decisions[slot] == 3u {
                    score_round(dirty_pairs[slot], phase, item % width, slot, NIL);
                }
            }
            if phase == 8u { phase = 14u; }
            if phase == 25u { phase = 31u; }
            if phase != 4u && phase != 21u && phase != 6u && phase != 7u && phase != 23u && phase != 24u {
                workgroupBarrier();
            }
        }
        if lane < n { store_candidate(dirty_ids[lane], lane); }
        workgroupBarrier();
    }
    storageBarrier();
}

fn refresh_tournament(lane: u32) {
    if lane == 0u { refresh_required = atomicLoad(&need_refresh); }
    let refresh = workgroupUniformLoad(&refresh_required) != 0u;
    // A deferred pass repairs the groups used by sampling. On a serial
    // transition rebuild every skipped level before consulting the root.
    let rebuild = boundaries[0] == 0u && boundaries[3] != 0u;
    var children = cfg.edges;
    for (var level = 0u; level < 4u; level++) {
        let full = rebuild && (level == 2u || (level == 1u && sample_directly()));
        if lane == 0u {
            if level == 0u { nodes_in_level = boundaries[region(7u)]; }
            else if full { nodes_in_level = (children + 63u) / 64u; }
            else if level < 3u { nodes_in_level = boundaries[region(14u + level)]; }
            else { nodes_in_level = 1u; }
        }
        let count = workgroupUniformLoad(&nodes_in_level);
        for (var first = 0u; first < count; first += 8u) {
            let end = min(first + 8u, count);
            if level == 0u && refresh { refresh_records(first, end, lane); }
            let span = 64u >> min(3u, 32u - countLeadingZeros(end - first - 1u));
            let row = first + lane / span;
            let sublane = lane % span;
            var winner = NIL;
            var node = 0u;
            if row < end {
                if level == 0u { node = boundaries[region(6u) + row]; }
                else if full { node = row; }
                else if level < 3u { node = boundaries[region(9u + level) + row]; }
                let limit = min(children, 64u * (node + 1u));
                for (var j = 64u * node + sublane; j < limit; j += span) {
                    var next = NIL;
                    if level == 0u {
                        let status = edges[j].z;
                        if status == 1u || status == 2u { next = j; }
                    } else if level == 1u { next = marks[cfg.vertices + j]; }
                    else { next = boundaries[region(10u + level) + j]; }
                    winner = first_candidate(winner, next);
                }
            }
            local_minima[lane] = winner;
            workgroupBarrier();
            for (var width = span / 2u; width > 0u; width >>= 1u) {
                if sublane < width {
                    local_minima[lane] = first_candidate(local_minima[lane], local_minima[lane + width]);
                }
                workgroupBarrier();
            }
            if sublane == 0u && row < end {
                if level == 0u { marks[cfg.vertices + node] = local_minima[lane]; }
                else { boundaries[region(11u + level) + node] = local_minima[lane]; }
            }
            workgroupBarrier();
        }
        storageBarrier();
        children = (children + 63u) / 64u;
    }
    if lane == 0u {
        atomicStore(&need_refresh, 0u);
        if rebuild { boundaries[3] = 0u; }
    }
    storageBarrier();
    workgroupBarrier();
}

// Forecasts predict positions, costs and local remappings. Only a proven
// ordered prefix may commit them. Other candidates use the serial checks.
// The face scratch is disjoint from active member rows and the tournament.
// A fallback invalidates this table when its face list reaches the upper tail.
const LINES: u32 = 128u;
const STRIP: u32 = 208u;
const CACHE_RECORDS: u32 = 12u;
fn has_forecasts() -> bool { return arrayLength(&marks) >= affected_base() + STRIP * LINES; }
fn cache_start(bucket: u32) -> u32 { return arrayLength(&marks) - STRIP * (LINES - bucket); }


// Two winners per bucket are available for a prefix. The first omitted
// key is a bound on every remaining contender in the bucket.
var<workgroup> runner_up: array<u32, 64>;
var<workgroup> sample_faces: atomic<u32>;
var<workgroup> sample_erased: atomic<u32>;
var<workgroup> saved_order: array<atomic<u32>, 2>;
fn prepare_sample(best: u32, lane: u32, n: u32, base: u32) {
    if lane == 0u {
        atomicStore(&joint_faces, 0u);
        atomicStore(&cache_faces, 0u);
        atomicStore(&cache_edges, 0u);
        atomicStore(&sample_faces, 0u);
        atomicStore(&sample_erased, 0u);
        atomicStore(&saved_order[0], 0u);
        atomicStore(&saved_order[1], 0u);
        atomicStore(&declined, 0u);
    }
    if lane < CACHE_RECORDS { marks[base + 32u + 12u * lane] = NIL; }
    workgroupBarrier();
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
        face_id = read_face(row.x, offset);
        face = faces[face_id].xyz;
        if face.x != NIL {
            if !on_low { atomicOr(&sample_faces, bit); }
            if !has(face, endpoint) { atomicStore(&declined, 1u); }
            if boundaries[arrayLength(&boundaries) - 1u] != 0u {
                // Every retry the ordered scan would visit has a tagged
                // endpoint on a live face. A stale tag is conservative.
                let tags = region(2u);
                if boundaries[tags + face.x] == NIL || boundaries[tags + face.y] == NIL
                    || boundaries[tags + face.z] == NIL {
                    atomicStore(&declined, 1u);
                }
            }
            if has(face, low) && has(face, high) {
                if on_low {
                    atomicOr(&joint_faces, bit);
                }
            } else {
                atomicOr(&cache_faces, bit);
                if geom(face, low, high, bitcast<vec3<f32>>(placed)) != 0u {
                    atomicStore(&declined, 1u);
                }
            }
        }
        fan_faces[lane] = vec4<u32>(face, face_id);
        edge_id = read_edge(row.y, offset);
        edge = edges[edge_id];
        if edge.z != 0u && edge_id != best {
            let other = select(edge.x, edge.y, edge.x == endpoint);
            if edge.z != 2u || (edge.x != endpoint && edge.y != endpoint)
                || other == low || other == high {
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
    storageBarrier();
    let dirty = atomicLoad(&live_edges);
    let edited = atomicLoad(&sample_faces);
    let active_edges = countOneBits(dirty);
    let changed_faces = countOneBits(edited);
    let ready = countOneBits(joint) == 2u && a != b && atomicLoad(&declined) == 0u
        && active_edges <= CACHE_RECORDS && changed_faces <= CACHE_RECORDS;
    if lane < n && (dirty & bit) != 0u {
        let index = countOneBits(dirty & (bit - 1u));
        let neighbor = select(edge.x, edge.y, edge.x == endpoint);
        if index < CACHE_RECORDS && edge.z == 2u && (edge.x == endpoint || edge.y == endpoint)
            && neighbor != low && neighbor != high {
            let item = base + 32u + 12u * index;
            marks[item] = edge_id;
            marks[item + 1u] = neighbor;
            marks[item + 2u] = pos[neighbor].w;
            if !on_low && (neighbor == a || neighbor == b) {
                atomicOr(&sample_erased, 1u << index);
            } else {
                atomicOr(&cache_edges, bit);
            }
        }
    }
    if ready && lane < n && (edited & bit) != 0u {
        let index = countOneBits(edited & (bit - 1u));
        marks[base + 176u + index] = face_id;
    }
    workgroupBarrier();
    let keep = atomicLoad(&cache_edges);
    let live = atomicLoad(&cache_faces);
    let number = countOneBits(keep);
    let saving = ready && number <= 9u && number == countOneBits(live);
    if saving && lane < n {
        if (live & bit) != 0u {
            marks[base + 191u + countOneBits(live & (bit - 1u))] = face_id;
        }
        if (keep & bit) != 0u {
            let dst = retained_order(keep, lane);
            let src = countOneBits(dirty & (bit - 1u));
            atomicOr(&saved_order[dst / 8u], src << (4u * (dst % 8u)));
        }
    }
    workgroupBarrier();
    if ready && lane == 0u {
        let erased = atomicLoad(&sample_erased);
        if countOneBits(erased) == 2u {
            marks[base + 30u] = active_edges;
            marks[base + 31u] = changed_faces;
            marks[base + 188u] = min(left.w, right.w);
            marks[base + 189u] = max(left.w, right.w);
            marks[base + 190u] = erased;
            marks[base + 200u] = atomicLoad(&saved_order[0]);
            marks[base + 201u] = atomicLoad(&saved_order[1]);
            marks[base + 202u] = select(0u, (number << 4u)
                | countOneBits(keep & before_slot(row_split[0])), saving);
            marks[base + 204u] = marks[next_base() + high];
        }
    }
}

// Partition whole leaves or parents. For two successive winners the only
// hidden contenders are the sibling leaves and edges under their paths.
// Every other subtree still contributes its original minimum.
const PARTITIONS: u32 = LINES / 2u;
// For at most 64 leaves per bucket, each lane can hold a leaf minimum.
// Interleaving leaves keeps all buckets busy even on a shallow tree.
fn sample_directly() -> bool { return cfg.edges <= 64u * 64u * PARTITIONS; }
fn competing_id(known: u32, omit0: u32, omit1: u32, lane: u32, leaves: u32) -> u32 {
    if known == NIL { return NIL; }
    var value = NIL;
    let sibling = 64u * (known / 4096u) + lane;
    if !sample_directly() && sibling < leaves {
        let id = marks[cfg.vertices + sibling];
        if id != omit0 && id != omit1 { value = id; }
    }
    let id = 64u * (known / 64u) + lane;
    if id < cfg.edges && id != omit0 && id != omit1 {
        let flag = edges[id].z;
        if flag == 1u || flag == 2u { value = first_candidate(value, id); }
    }
    return value;
}

fn record_front(lane: u32, base: u32, best: u32, omitted: u32) {
    if lane == 0u {
        marks[base] = best;
        marks[base + 205u] = omitted;
        marks[base + 203u] = NIL;
        marks[base + 30u] = 0u;
        if best != NIL {
            let ends = edges[best].xy;
            let length = exact_edge_length(best);
            marks[base + 1u] = ends.x;
            marks[base + 2u] = ends.y;
            marks[base + 28u] = length.x;
            marks[base + 29u] = length.y;
            marks[base + 206u] = rec[best].cost.x;
            marks[base + 207u] = rec[best].cost.y;
        }
    }
}

fn sample_bucket(bucket: u32, lane: u32) {
    if !has_forecasts() { return; }
    // The progress words are shared across the dispatch. Publish the
    // decision through workgroup memory before any lane can leave.
    if lane == 0u {
        phase_state = u32(boundaries[0] == 0u && boundaries[1] != 0u && state[12] >= boundaries[2]);
    }
    if workgroupUniformLoad(&phase_state) != 0u {
        if lane < 2u {
            let idle = cache_start(bucket + PARTITIONS * lane);
            marks[idle] = NIL;
            marks[idle + 30u] = NIL;
            marks[idle + 203u] = NIL;
        }
        return;
    }
    var winner = NIL;
    let leaves = (cfg.edges + 63u) / 64u;
    let parents = (leaves + 63u) / 64u;
    // Each lane owns one group minimum, also used for the omitted key.
    // With direct sampling only the winning leaves need a second scan.
    let group = bucket + PARTITIONS * lane;
    if sample_directly() {
        if group < leaves { winner = marks[cfg.vertices + group]; }
    } else if group < parents { winner = boundaries[region(12u) + group]; }
    local_minima[lane] = winner;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
        if lane < width {
            local_minima[lane] = first_candidate(local_minima[lane], local_minima[lane + width]);
        }
        workgroupBarrier();
    }
    let best = local_minima[0];
    var lower = select(winner, NIL, winner == best);
    lower = first_candidate(lower, competing_id(best, best, NIL, lane, leaves));
    runner_up[lane] = lower;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
        if lane < width {
            runner_up[lane] = first_candidate(runner_up[lane], runner_up[lane + width]);
        }
        workgroupBarrier();
    }
    let second = runner_up[0];
    var lower_third = select(winner, NIL, winner == best || winner == second);
    if second == NIL { lower_third = NIL; }
    else {
        let left = competing_id(best, best, second, lane, leaves);
        let right = competing_id(second, best, second, lane, leaves);
        lower_third = first_candidate(lower_third, first_candidate(left, right));
    }
    local_minima[lane] = lower_third;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
        if lane < width {
            local_minima[lane] = first_candidate(local_minima[lane], local_minima[lane + width]);
        }
        workgroupBarrier();
    }
    let omitted = local_minima[0];
    record_front(lane, cache_start(bucket), best, omitted);
    record_front(lane, cache_start(bucket + PARTITIONS), second, omitted);
}

// After a complete validated prefix every affected edge already has its
// final key. Each sampling workgroup repairs just the minima that it
// reads. In direct mode the parent level is deferred until serial use.
fn repair_bucket(bucket: u32, lane: u32) {
    if lane == 0u {
        let waiting = boundaries[1] != 0u && state[12] >= boundaries[2];
        phase_state = u32(!waiting && has_forecasts() &&
            boundaries[0] == 0u && boundaries[3] != 0u);
    }
    if workgroupUniformLoad(&phase_state) == 0u { return; }
    let leaves = (cfg.edges + 63u) / 64u;
    for (var level = 0u; level < select(2u, 1u, sample_directly()); level++) {
        if lane == 0u { atomicStore(&score_cursor, 0u); }
        workgroupBarrier();
        let length = boundaries[region(select(7u, 15u, level == 1u))];
        let list = region(select(6u, 10u, level == 1u));
        for (var j = lane; j < length; j += 64u) {
            let node = boundaries[list + j];
            let parent = select(node / 64u, node, level == 1u || sample_directly());
            if parent % PARTITIONS == bucket {
                let index = atomicAdd(&score_cursor, 1u);
                to_score[index] = node;
            }
        }
        workgroupBarrier();
        if lane == 0u { queue_count = atomicLoad(&score_cursor); }
        let n = workgroupUniformLoad(&queue_count);
        for (var i = 0u; i < n; i++) {
            let node = to_score[i];
            let index = 64u * node + lane;
            var entry = NIL;
            if level == 0u {
                if index < cfg.edges {
                    let status = edges[index].z;
                    if status == 1u || status == 2u { entry = index; }
                }
            } else if index < leaves { entry = marks[cfg.vertices + index]; }
            local_minima[lane] = entry;
            workgroupBarrier();
            for (var distance = 32u; distance > 0u; distance >>= 1u) {
                if lane < distance {
                    local_minima[lane] = first_candidate(local_minima[lane], local_minima[lane + distance]);
                }
                workgroupBarrier();
            }
            if lane == 0u {
                if level == 0u { marks[cfg.vertices + node] = local_minima[0]; }
                else { boundaries[region(12u) + node] = local_minima[0]; }
            }
            workgroupBarrier();
        }
        storageBarrier();
    }
}

fn pair_buckets(bucket: u32, lane: u32) {
    repair_bucket(bucket, lane);
    sample_bucket(bucket, lane);
}

@compute @workgroup_size(64)
fn sample_leaves(@builtin(workgroup_id) id: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    pair_buckets(id.x, lane);
}

// The first workgroup for each bucket also computes its exact ordinal.
// Concurrent workgroups only read the immutable key slots. Each of the
// first thirty-two ordinals is published to a disjoint word by its owner.
fn rival_before(current: u32, bucket: u32, j: u32, full: bool) -> bool {
    if j == bucket { return false; }
    let base = cache_start(bucket);
    let row = cache_start(j);
    let contender = marks[row];
    if current == NIL { return contender != NIL || j < bucket; }
    if contender == NIL { return false; }
    let a = vec2<u32>(marks[row + 206u], marks[row + 207u]);
    let b = vec2<u32>(marks[base + 206u], marks[base + 207u]);
    if !full || any(a != b) { return u64_lt(a, b); }
    let x = vec2<u32>(marks[row + 28u], marks[row + 29u]);
    let y = vec2<u32>(marks[base + 28u], marks[base + 29u]);
    if any(x != y) { return u64_lt(x, y); }
    let c = vec2<u32>(marks[row + 1u], marks[row + 2u]);
    let d = vec2<u32>(marks[base + 1u], marks[base + 2u]);
    if any(c != d) { return u64_lt(c, d); }
    return contender < current;
}
var<workgroup> cheaper: atomic<u32>;
var<workgroup> sampled: u32;
@compute @workgroup_size(64)
fn rank_forecasts(@builtin(workgroup_id) id: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    if !has_forecasts() { return; }
    let bucket = id.x;
    let base = cache_start(bucket);
    let current = marks[base];
    if current != NIL {
        for (var j = lane; j < LINES; j += 64u) {
            if rival_before(current, bucket, j, true) { atomicAdd(&cheaper, 1u); }
        }
    }
    workgroupBarrier();
    if lane == 0u {
        sampled = select(NIL, atomicLoad(&cheaper), current != NIL);
        if sampled < 32u { marks[cache_start(sampled) + 203u] = bucket; }
    }
    let rank = workgroupUniformLoad(&sampled);
    if rank >= 32u { return; }
    let best = current;
    if lane == 0u {
        fan_count = gather_fan(best);
        atomicStore(&live_edges, 0u);
    }
    let n = workgroupUniformLoad(&fan_count);
    if n == 0u { return; }
    let low = marks[base + 1u];
    let high = marks[base + 2u];
    if lane == 0u {
        marks[base + 3u] = pos[low].w;
        marks[base + 4u] = pos[high].w;
    }
    if lane < 10u {
        let a = 20u * low + 2u * lane;
        let b = 20u * high + 2u * lane;
        let next = f64_add(vec2<u32>(q[a], q[a + 1u]), vec2<u32>(q[b], q[b + 1u]));
        marks[base + 5u + 2u * lane] = next.x;
        marks[base + 6u + 2u * lane] = next.y;
    }
    if lane < 3u { marks[base + 25u + lane] = rec[best].placed[lane]; }
    prepare_sample(best, lane, n, base);
}

@compute @workgroup_size(64)
fn score_samples(@builtin(workgroup_id) id: vec3<u32>,
                 @builtin(num_workgroups) dimensions: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    if !has_forecasts() { return; }
    // One workgroup per potentially live edge of each ranked forecast.
    let index = id.y * dimensions.x + id.x;
    let slot = index % CACHE_RECORDS;
    if lane == 0u {
        phase_state = NIL;
        if marks[cache_start(0u) + 30u] != NIL {
            phase_state = marks[cache_start(index / CACHE_RECORDS) + 203u];
        }
    }
    let bucket = workgroupUniformLoad(&phase_state);
    if bucket == NIL { return; }
    let base = cache_start(bucket);
    let item = base + 32u + 12u * slot;
    if lane == 0u {
        let live = marks[base + 30u];
        sampled = u32(slot < live && marks[item] != NIL && (marks[base + 190u] & (1u << slot)) == 0u);
    }
    if workgroupUniformLoad(&sampled) == 0u { return; }
    let low = marks[base + 1u];
    let other = marks[item + 1u];
    let pair = vec2<u32>(min(low, other), max(low, other));
    for (var phase = 0u; phase < 32u; phase++) {
        if phase == 19u && workgroupUniformLoad(&decisions[0]) != 3u { break; }
        score_round(pair, phase, lane, 0u, base);
        if phase == 8u { phase = 14u; }
        if phase == 25u { phase = 31u; }
        if phase != 4u && phase != 21u && phase != 6u && phase != 7u && phase != 23u && phase != 24u {
            workgroupBarrier();
        }
    }
    if lane == 0u {
        let s = scored_record(0u);
        marks[item + 3u] = work[0][LENGTH].y;
        marks[item + 4u] = s.cost.x;
        marks[item + 5u] = s.cost.y;
        marks[item + 6u] = s.parameter.x;
        marks[item + 7u] = s.parameter.y;
        marks[item + 8u] = s.placed.x;
        marks[item + 9u] = s.placed.y;
        marks[item + 10u] = s.placed.z;
        marks[item + 11u] = s.placed.w;
    }
}

fn sample_handle(best: u32) -> u32 {
    if best == NIL { return NIL; }
    let bucket = (best / select(4096u, 64u, sample_directly())) % PARTITIONS;
    var base = cache_start(bucket);
    if marks[base] != best { base = cache_start(bucket + PARTITIONS); }
    if marks[base] != best || marks[base + 30u] == 0u { return NIL; }
    let e = edges[best];
    if marks[base + 1u] != e.x || marks[base + 2u] != e.y { return NIL; }
    if pos[e.x].w != marks[base + 3u] || pos[e.y].w != marks[base + 4u] { return NIL; }
    return base;
}

// A fast update has just saved the old key. Its lane may install the
// corresponding forecast directly if the physical ID and both new
// endpoints are unchanged. Otherwise leave the edge for exact rescoring.
fn install_sample(base: u32, serial: u32, edge_id: u32, e: vec4<u32>) -> vec4<u32> {
    if base == NIL || serial >= CACHE_RECORDS || e.z != 1u { return e; }
    // A forecast that retired this edge did not compute a new score.
    if (marks[base + 190u] & (1u << serial)) != 0u { return e; }
    let item = base + 32u + 12u * serial;
    if marks[item] != edge_id { return e; }
    let low = marks[base + 1u];
    let other = marks[item + 1u];
    if e.x != min(low, other) || e.y != max(low, other) || pos[other].w != marks[item + 2u] {
        return e;
    }
    rec[edge_id] = Record(
        vec2<u32>(marks[item + 4u], marks[item + 5u]),
        vec2<u32>(marks[item + 6u], marks[item + 7u]),
        vec4<u32>(marks[item + 8u], marks[item + 9u], marks[item + 10u], marks[item + 11u]));
    return vec4<u32>(e.xy, 2u, marks[item + 3u]);
}

// Determine each candidate's place in the initial complete ordering. A
// transaction can follow another only if it touches neither endpoint of
// the earlier transaction and all changed prices still rank after it.
var<workgroup> prefix_scores: array<vec4<u32>, 32>;
var<workgroup> prefix_ids: array<vec4<u32>, 32>;
var<workgroup> prefix_order: array<u32, 32>;
var<workgroup> prefix_offset: array<u32, 33>;
var<workgroup> prefix_limit: atomic<u32>;
var<workgroup> prefix_presence: array<atomic<u32>, 128>;
fn prefix_hash(id: u32) -> u32 { return (id * 0x9e3779b9u) >> 25u; }
var<workgroup> prefix_width: u32;
var<workgroup> prefix_leaves: array<u32, 416>;
var<workgroup> prefix_sizes: array<atomic<u32>, 3>;

fn key_before(a: vec4<u32>, i: vec4<u32>, b: vec4<u32>, j: vec4<u32>) -> bool {
    if any(a.xy != b.xy) { return u64_lt(a.xy, b.xy); }
    if any(a.zw != b.zw) { return u64_lt(a.zw, b.zw); }
    if any(i.xy != j.xy) { return u64_lt(i.xy, j.xy); }
    return i.z < j.z;
}

fn prefix_ordering(lane: u32, count: u32) {
    if lane < count {
        let bucket = marks[cache_start(lane) + 203u];
        prefix_order[lane] = bucket;
        if bucket != NIL {
            let base = cache_start(bucket);
            let id = marks[base];
            prefix_scores[lane] = vec4<u32>(rec[id].cost, exact_edge_length(id));
            let ends = edges[id].xy;
            prefix_ids[lane] = vec4<u32>(ends, id, marks[base + 30u]);
            atomicOr(&prefix_presence[prefix_hash(ends.x)], 1u << lane);
            atomicOr(&prefix_presence[prefix_hash(ends.y)], 1u << lane);
        }
    }
    var best = NIL;
    for (var i = lane; i < LINES; i += 64u) {
        best = first_candidate(best, marks[cache_start(i) + 205u]);
    }
    runner_up[lane] = best;
    if lane == 0u { atomicStore(&prefix_limit, count); }
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
        if lane < width {
            runner_up[lane] = first_candidate(runner_up[lane], runner_up[lane + width]);
        }
        workgroupBarrier();
    }
}

fn prefix_neighbors(ordinal: u32, member: u32, count: u32) {
    if ordinal >= count { return; }
    let slot = prefix_order[ordinal];
    if slot == NIL {
        atomicMin(&prefix_limit, ordinal);
        return;
    }
    let info = prefix_ids[ordinal];
    if info.w == 0u || (ordinal == 0u && info.z != boundaries[region(14u)])
        || (ordinal != 0u && first_candidate(info.z, runner_up[0]) != info.z) {
        atomicMin(&prefix_limit, ordinal);
        return;
    }
    for (var m = member; m < ordinal; m += 2u) {
        let earlier = prefix_order[m];
        if earlier != NIL {
            let xy = prefix_ids[m].xy;
            if any(info.xy == xy.xx) || any(info.xy == xy.yy) { atomicMin(&prefix_limit, ordinal); }
        }
    }
    let base = cache_start(slot);
    let killed = marks[base + 190u];
    for (var k = member; k < info.w; k += 2u) {
        let item = base + 32u + 12u * k;
        let other = marks[item + 1u];
        // A missing bit disproves adjacency. Resolve every possible
        // collision by comparing both full vertex IDs.
        var possible = atomicLoad(&prefix_presence[prefix_hash(other)]) & ((1u << ordinal) - 1u);
        while possible != 0u {
            let i = firstTrailingBit(possible);
            if any(prefix_ids[i].xy == vec2<u32>(other)) {
                atomicMin(&prefix_limit, ordinal);
                return;
            }
            possible &= possible - 1u;
        }
        if (killed & (1u << k)) == 0u {
            let price = vec2<u32>(marks[item + 4u], marks[item + 5u]);
            // The selected keys are in full sorted order.
            if prefix_order[count - 1u] != NIL && u64_lt(prefix_scores[count - 1u].xy, price) {
                continue;
            }
            for (var i = ordinal + 1u; i < count; i++) {
                let later = prefix_order[i];
                if later != NIL && !u64_lt(prefix_scores[i].xy, price) {
                    let key = vec4<u32>(price, marks[item + 11u], marks[item + 3u]);
                    let id = vec4<u32>(min(info.x, other), max(info.x, other), marks[item], 0u);
                    if !key_before(prefix_scores[i], prefix_ids[i], key, id) {
                        atomicMin(&prefix_limit, i);
                        break;
                    }
                }
            }
        }
    }
}

fn prefix_capacity(count: u32) {
    let history = 16u + 8u * cfg.count;
    let capacity = (arrayLength(&state) - history - 2u) / 9u;
    var cumulative = 0u;
    prefix_offset[0] = 0u;
    for (var k = 0u; k < count; k++) {
        let slot = prefix_order[k];
        if slot == NIL { break; }
        cumulative += prefix_ids[k].w;
        if state[1] + k >= cfg.count || state[history] + cumulative > capacity || state[12] + k >= 0x3fffffffu {
            atomicMin(&prefix_limit, k);
            break;
        }
        prefix_offset[k + 1u] = cumulative;
    }
}

fn prefix_boundary(best: u32, rank: u32) {
    let offset = boundary(0u, rank);
    let key = retirement_key(best);
    var replace = state[13] <= rank;
    if !replace {
        for (var j = 0u; j < 8u; j++) {
            let prior = boundaries[offset + j];
            if key[j] != prior { replace = key[j] > prior; break; }
        }
    }
    if replace {
        for (var j = 0u; j < 8u; j++) { boundaries[offset + j] = key[j]; }
    }
}

fn prefix_commit(ordinal: u32, member: u32) {
    let slot = prefix_order[ordinal];
    let base = cache_start(slot);
    let info = prefix_ids[ordinal];
    let low = info.x;
    let high = info.y;
    let best = info.z;
    let rank = state[1] + ordinal;
    let history = 16u + 8u * cfg.count;
    let prior = state[history] + prefix_offset[ordinal];
    let index = prefix_offset[ordinal] + ordinal;
    if member == 0u {
        prefix_boundary(best, rank);
        let trace = 16u + 8u * rank;
        state[trace] = low;
        state[trace + 1u] = high;
        state[trace + 2u] = marks[base + 188u];
        state[trace + 3u] = marks[base + 189u];
        state[trace + 4u] = rec[best].parameter.x;
        state[trace + 5u] = rec[best].parameter.y;
        state[trace + 6u] = rec[best].cost.x;
        state[trace + 7u] = rec[best].cost.y;
        let next = marks[next_base() + low];
        marks[next_base() + low] = marks[next_base() + high];
        marks[next_base() + high] = next;
        prefix_leaves[index] = best / 64u;
    }
    let erased = marks[base + 190u];
    for (var k = member; k < info.w; k += 2u) {
        let item = base + 32u + 12u * k;
        let id = marks[item];
        let other = marks[item + 1u];
        save_prior(id, history, prior + k, rank + 1u);
        prefix_leaves[index + k + 1u] = id / 64u;
        if (erased & (1u << k)) != 0u {
            edges[id].z = 0u;
        } else {
            rec[id] = Record(
                vec2<u32>(marks[item + 4u], marks[item + 5u]),
                vec2<u32>(marks[item + 6u], marks[item + 7u]),
                vec4<u32>(marks[item + 8u], marks[item + 9u], marks[item + 10u], marks[item + 11u]));
            edges[id] = vec4<u32>(min(low, other), max(low, other), 2u, marks[item + 3u]);
        }
    }
    let changed = marks[base + 31u];
    for (var k = member; k < changed; k += 2u) {
        let id = marks[base + 176u + k];
        let f = faces[id].xyz;
        if has(f, low) { faces[id].x = NIL; }
        else { faces[id] = vec4<u32>(select(f, vec3<u32>(low), f == vec3<u32>(high)), 0u); }
    }
    for (var j = member; j < 20u; j += 2u) {
        q[20u * low + j] = marks[base + 5u + j];
    }
    let dst = 20u * marks[base + 204u];
    let number = marks[base + 202u] >> 4u;
    if member == 0u {
        q[dst] = number;
        q[dst + 1u] = marks[base + 202u] & 15u;
    }
    for (var j = member; j < number; j += 2u) {
        let order = marks[base + 200u + j / 8u];
        let index_in_row = (order >> (4u * (j % 8u))) & 15u;
        q[dst + 2u + j] = marks[base + 191u + j];
        q[dst + 11u + j] = marks[base + 32u + 12u * index_in_row];
    }
}

// Give each changed leaf an exact, bounded chain in the workgroup. A
// node's list position is irrelevant to the ranking, which is a strict
// total order. Publish each node exactly once before the level barrier.
// The admitted mesh cap is 65,535 leaves, 1,024 parents and 16 roots.
var<workgroup> leaf_head: array<atomic<u32>, 128>;
var<workgroup> parent_seen: array<atomic<u32>, 32>;
var<workgroup> grand_seen: atomic<u32>;

fn prefix_publish(lane: u32, size: u32) {
    for (var i = lane; i < size; i += 64u) {
        let leaf = prefix_leaves[i];
        let bucket = (leaf * 0x9e3779b9u) >> 25u;
        let prior = atomicExchange(&leaf_head[bucket], i + 1u);
        prefix_leaves[i] = (leaf << 16u) | prior;
    }
    workgroupBarrier();
    for (var i = lane; i < size; i += 64u) {
        let packed_leaf = prefix_leaves[i];
        let leaf = packed_leaf >> 16u;
        var prior = packed_leaf & 0xffffu;
        while prior != 0u {
            let item = prefix_leaves[prior - 1u];
            if (item >> 16u) == leaf { break; }
            prior = item & 0xffffu;
        }
        if prior != 0u { continue; }
        let first = atomicAdd(&prefix_sizes[0], 1u);
        boundaries[region(6u) + first] = leaf;
        let parent = leaf / 64u;
        let flag = 1u << (parent % 32u);
        if (atomicOr(&parent_seen[parent / 32u], flag) & flag) != 0u { continue; }
        let second = atomicAdd(&prefix_sizes[1], 1u);
        boundaries[region(10u) + second] = parent;
        let grand = parent / 64u;
        let bit = 1u << grand;
        if (atomicOr(&grand_seen, bit) & bit) != 0u { continue; }
        let third = atomicAdd(&prefix_sizes[2], 1u);
        boundaries[region(11u) + third] = grand;
    }
    workgroupBarrier();
    if lane < 3u {
        let head = region(select(7u, 14u + lane, lane != 0u));
        boundaries[head] = atomicLoad(&prefix_sizes[lane]);
    }
}

fn commit_prefix(lane: u32, count: u32, floor_steps: u32) -> u32 {
    prefix_ordering(lane, count);
    if lane == 0u && boundaries[3] != 0u {
        let slot = prefix_order[0];
        var root = runner_up[0];
        if slot != NIL { root = first_candidate(root, prefix_ids[0].z); }
        boundaries[region(14u)] = root;
    }
    storageBarrier();
    let ordinal = lane / 2u;
    let member = lane % 2u;
    prefix_neighbors(ordinal, member, count);
    if lane == 0u { prefix_capacity(count); }
    if lane < 3u { atomicStore(&prefix_sizes[lane], 0u); }
    workgroupBarrier();
    if lane == 0u { prefix_width = atomicLoad(&prefix_limit); }
    let width = workgroupUniformLoad(&prefix_width);
    storageBarrier();
    if width < 2u { return 0u; }
    if ordinal < width { prefix_commit(ordinal, member); }
    // The predecessor keys depend on the incoming endpoint generations.
    // All reads finish before the new positions and counters are visible.
    storageBarrier();
    workgroupBarrier();
    let total = prefix_offset[width];
    if ordinal < width && member == 0u {
        let info = prefix_ids[ordinal];
        let placed = rec[info.z].placed.xyz;
        edges[info.z].z = 0u;
        pos[info.x] = vec4<u32>(placed, pos[info.x].w + 1u);
        pos[info.y].w = NIL;
    }
    if lane == 0u {
        let history = 16u + 8u * cfg.count;
        state[history] += total;
        state[12] += width;
        state[1] += width;
        state[13] = state[1];
    }
    prefix_publish(lane, total + width);
    storageBarrier();
    if width >= floor_steps {
        if lane == 0u { boundaries[3] = 1u; }
    } else {
        refresh_tournament(lane);
    }
    return width;
}

// The host checks progress every 512 attempts, then every 32 tail attempts.
// Keep its exact number of dispatches and every check at the same ordinal.
// An unambiguous prefix can get ahead by up to twenty-four steps, which lets a
// later group stop early on uncertainty without changing either fence.
var<workgroup> mandatory_steps: u32;
var<workgroup> repeated: u32;
@compute @workgroup_size(64)
fn advance(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        dirty_epoch = 0u;
        overwritten = 0u;
        repeated = u32(boundaries[0] != 0u);
        mandatory_steps = 0u;
        scheduled = 0u;
        if repeated == 0u {
            let attempted = state[12];
            // These header words belong to suffix generation only after
            // the first sweep. start_suffix overwrites both before replay.
            if boundaries[1] == 0u {
                let quota = select(32u, min(512u, cfg.count - attempted), attempted < cfg.count);
                boundaries[1] = (quota + 7u) / 8u;
                boundaries[2] = attempted + quota;
            }
            let pending = boundaries[1] - 1u;
            let remaining = boundaries[2] - attempted;
            mandatory_steps = remaining - min(remaining, 8u * pending);
            scheduled = min(32u, remaining);
            boundaries[1] = pending;
        }
    }
    let count = workgroupUniformLoad(&scheduled);
    let floor_steps = workgroupUniformLoad(&mandatory_steps);
    if count == 0u && workgroupUniformLoad(&repeated) == 0u { return; }
    var valid = count != 0u && has_forecasts();
    var prefix = 0u;
    if valid { prefix = commit_prefix(lane, count, floor_steps); }
    let turns = max(1u, max(prefix, floor_steps));
    for (var step = prefix; step < turns; step++) {
        if lane == 0u {
            phase_state = u32(state[0] == 0u && state[1] < cfg.count);
            if dirty_epoch == 0u {
                dirty_epoch = state[12] + 1u;
                boundaries[region(7u)] = 0u;
                boundaries[region(15u)] = 0u;
                boundaries[region(16u)] = 0u;
            }
            sampled = NIL;
            if valid && phase_state != 0u { sampled = sample_handle(boundaries[region(14u)]); }
        }
        if workgroupUniformLoad(&phase_state) == 0u { return; }
        let slot = workgroupUniformLoad(&sampled);
        advance_one(lane, slot);
        if count == 0u { return; }
        storageBarrier();
        workgroupBarrier();
        if workgroupUniformLoad(&overwritten) != 0u { valid = false; }
        if lane == 0u { phase_state = u32(state[0] == 0u && state[1] < cfg.count); }
        if workgroupUniformLoad(&phase_state) == 0u { return; }
        refresh_tournament(lane);
        if lane == 0u { dirty_epoch = 0u; }
    }
}
