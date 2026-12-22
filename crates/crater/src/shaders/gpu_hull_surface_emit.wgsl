// Original IDs live in point.w. All stored offsets are bounded by Euler's formula.
@compute @workgroup_size(1)
fn emit(){
    let n=info.n;
    let verts=8u;let ranks=verts+4u*n;let tris=ranks+n;let facets=tris+8u*n;let rings=facets+8u*n;
    output[0]=0u;
    var v=0u;var edges=0u;var f=0u;var t=0u;var used=0u;
    for(var a=0u;a<n;a++){
        let degree=proposed[a*n+n-1u];
        if degree==n {output[0]=2u;return;}
        if degree==0u {output[ranks+a]=n;continue;}
        if degree<3u {output[0]=3u;return;}
        edges+=degree;
        output[ranks+a]=v;
        let p=point[a];
        output[verts+4u*v]=p.x;output[verts+4u*v+1u]=p.y;output[verts+4u*v+2u]=p.z;
        output[verts+4u*v+3u]=p.w;v++;
    }
    for(var a=0u;a<n;a++){
        if output[ranks+a]==n {continue;}
        for(var slot=0u;slot<proposed[a*n+n-1u];slot++){
            let b=proposed[a*n+slot];let key=edge[a*n+b];
            if key.w!=1u || key.x!=a {continue;}
            if f>=2u*n || used>=6u*n {output[0]=4u;return;}
            let begin=used;let start=t;
            output[rings+used]=output[ranks+a];used++;
            var prev=a;var current=b;
            loop {
                if current==a {break;}
                if current<a || used>=6u*n || used-begin>=n {output[0]=5u;return;}
                output[rings+used]=output[ranks+current];used++;
                if prev!=a {
                    if t>=2u*n {output[0]=6u;return;}
                    let slot=tris+4u*t;
                    output[slot]=output[ranks+a]; output[slot+1u]=output[ranks+prev];
                    output[slot+2u]=output[ranks+current];output[slot+3u]=f;t++;
                }
                var next=n;
                for(var slot=0u;slot<proposed[current*n+n-1u];slot++){
                    let k=proposed[current*n+slot];
                    if all(edge[current*n+k]==key) {
                        if next!=n {output[0]=7u;return;} next=k;
                    }
                }
                if next==n {output[0]=8u;return;}
                prev=current;current=next;
            }
            if used-begin<3u {output[0]=9u;return;}
            let slot=facets+4u*f;output[slot]=begin;output[slot+1u]=used;
            output[slot+2u]=start;output[slot+3u]=t;f++;
        }
    }
    output[1]=v;output[2]=t;output[3]=f;output[4]=used;output[5]=edges;
    if v<4u || used!=edges || edges%2u!=0u || v+f!=edges/2u+2u || t!=2u*v-4u {
        output[0]=10u;return;
    }
    // Convert the geometry-sort scratch mapping to one disposition per input point.
    for(var i=0u;i<n;i++){output[ranks+i]=n;}
    for(var i=0u;i<v;i++){output[ranks+output[verts+4u*i+3u]]=i;}
    output[0]=1u;
}
