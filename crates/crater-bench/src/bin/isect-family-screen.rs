// Crater intersection-family screen (wave 16), derived from the wave-16
// "isect" coverage runner: intersection graphs, N-mesh graphs,
// arrangements, outer shells and per-side domains. Lane: cpu-only (none of
// these operations has a GPU path in Crater; gpu-cpu / gpu-only are n/a).
//
//   cr_w16i OP INPUT COPIES SAMPLES [PARAM ...]
//
// OP / INPUT / PARAMs:
//   binary-graph     A.sfp  B.sfp [oneshot|prepared]   trace_mesh_intersection /
//                                                      MeshColliderInstance::trace_intersection
//   self-graph       SOUP.sfp [oneshot|prepared]       MeshCollider::trace_self_intersection
//   nary-graph       A.sfp  B.sfp C.sfp ...            trace_nary_mesh_intersection
//   arrangement      A.sfp  B.sfp [oneshot|prepared]   arrange_mesh_intersection /
//                                                      MeshColliderInstance::arrange_intersection
//   self-arrangement SOUP.sfp [oneshot|prepared]       MeshCollider::arrange_self_intersection
//   outer-shell      SOUP.sfp [nonzero|parity]         extract_outer_shell (RegularizedBoundary)
//   domains          MESH.sfp                          decompose_mesh_domains (defaults)
//   hash-check       A.sfp 1 1 B.sfp SOUP.sfp              graph, arrangement and provenance digests
//   weld-arranged    SOUP.sfp 1 1 OUT.sfp                  fixture generator (not timed): self
//                                                      arrangement + weld of contact_vertex_equivalence
//
// Timing protocol of CONVENTIONS.md: setup (Mesh construction; colliders for
// `prepared`) outside the clock; first timed call = one_hit_ms; >= 3 warm calls
// and 500 ms; up to SAMPLES timed calls, W16_MAX_MS stops sampling once >= 5
// samples exist. Results are held until the clock stops. W16_DUMP=path writes
// the counts of the last result as JSON (agreement input).
use crater::{
    ArrangementOptions, DomainFaceSide, IntersectionOptions, Mat4, Mesh, MeshCollider,
    MeshDomainOptions, MeshInstance, NaryIntersectionOptions, OuterShellBoundarySelection,
    OuterShellFillRule, OuterShellOptions, OuterShellSemantics, arrange_mesh_intersection,
    decompose_mesh_domains, extract_outer_shell, trace_mesh_intersection,
    trace_nary_mesh_intersection,
};
use std::time::Instant;

#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn read_sfp(path: &str) -> Mesh {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    assert!(b.len() >= 20 && &b[..4] == b"SFP1", "not SFP1: {path}");
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (nv, nf) = (u(4) as usize, u(8) as usize);
    assert_eq!(b.len(), 20 + 12 * (nv + nf));
    let mut v = Vec::with_capacity(nv);
    for i in 0..nv {
        let o = 20 + 12 * i;
        v.push([f32::from_bits(u(o)), f32::from_bits(u(o + 4)), f32::from_bits(u(o + 8))]);
    }
    let mut t = Vec::with_capacity(nf);
    for i in 0..nf {
        let o = 20 + 12 * nv + 12 * i;
        t.push([u(o), u(o + 4), u(o + 8)]);
    }
    Mesh::new(v, t).expect("valid mesh")
}

fn write_sfp(path: &str, v: &[[f32; 3]], t: &[[u32; 3]]) {
    let mut out = Vec::with_capacity(20 + 12 * (v.len() + t.len()));
    out.extend(b"SFP1");
    for w in [v.len() as u32, t.len() as u32, 0, 0] {
        out.extend(w.to_le_bytes());
    }
    for p in v {
        for c in p {
            out.extend(c.to_le_bytes());
        }
    }
    for f in t {
        for i in f {
            out.extend(i.to_le_bytes());
        }
    }
    std::fs::write(path, out).expect("write sfp");
}

fn q(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() as f64 * q).ceil() as usize).saturating_sub(1)]
}

struct Timing {
    one_hit: f64,
    warmups: usize,
    samples: Vec<f64>,
}

fn measure<R, F: FnMut() -> R>(n: usize, mut f: F) -> (Timing, R) {
    let budget = std::env::var("W16_MAX_MS").ok().map(|v| v.parse::<f64>().unwrap());
    let t = Instant::now();
    let mut last = f();
    let one_hit = t.elapsed().as_secs_f64() * 1e3;
    let warm = Instant::now();
    let mut warmups = 0;
    while warmups < 3 || warm.elapsed().as_secs_f64() < 0.5 {
        drop(last);
        last = f();
        warmups += 1;
    }
    let mut samples = Vec::with_capacity(n);
    let sampling = Instant::now();
    for _ in 0..n {
        if budget.is_some_and(|ms| samples.len() >= 5 && sampling.elapsed().as_secs_f64() * 1e3 > ms) {
            break;
        }
        drop(last); // previous result released outside the clock
        let t = Instant::now();
        last = f();
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    (Timing { one_hit, warmups, samples }, last)
}

fn area_volume(m: &Mesh) -> (f64, f64) {
    let v = m.vertices();
    let (mut area, mut vol) = (0.0, 0.0);
    for t in m.triangles() {
        let [a, b, c] = t.map(|i| v[i as usize].map(f64::from));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
    }
    (area, vol)
}

fn graph_counts(
    points: usize,
    segments: usize,
    paths: &[crater::IntersectionPath],
    junctions: usize,
    contacts: usize,
    coplanar: usize,
) -> String {
    let closed = paths.iter().filter(|p| p.closed).count();
    let path_points: usize = paths.iter().map(|p| p.points.len()).sum();
    format!(
        "\"points\":{points},\"segments\":{segments},\"paths\":{},\"closed_paths\":{closed},\"path_points\":{path_points},\"junctions\":{junctions},\"point_contacts\":{contacts},\"coplanar_overlaps\":{coplanar}",
        paths.len()
    )
}

fn arranged_counts(prefix: &str, a: &crater::ArrangedMesh) -> String {
    let (area, vol) = area_volume(&a.mesh);
    format!(
        "\"{prefix}vertices\":{},\"{prefix}triangles\":{},\"{prefix}embedded_points\":{},\"{prefix}embedded_edges\":{},\"{prefix}area\":{area},\"{prefix}signed_volume\":{vol}",
        a.mesh.vertex_count(),
        a.mesh.triangle_count(),
        a.intersection_points.len(),
        a.intersection_edges.len()
    )
}

// Debug writes finite floats in round-trippable form, including signed zero.
// Stream the full public data into XXH3 so the probe needs no second mesh.
fn digest(value: &impl std::fmt::Debug) -> String {
    use std::fmt::{self, Write};
    struct Writer(xxhash_rust::xxh3::Xxh3);
    impl Write for Writer {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            self.0.update(text.as_bytes());
            Ok(())
        }
    }
    let mut writer = Writer(xxhash_rust::xxh3::Xxh3::new());
    write!(writer, "{value:?}").unwrap();
    format!("{:032x}", writer.0.digest128())
}

fn geometry_digest(a: &crater::ArrangedMesh) -> String {
    digest(&(a.mesh.vertices(), a.mesh.triangles()))
}

fn arranged_digest(a: &crater::ArrangedMesh) -> String {
    digest(&(
        a.mesh.vertices(), a.mesh.triangles(), a.mesh.attributes(), a.mesh.triangle_materials(),
        &a.intersection_points, &a.intersection_edges, &a.vertex_provenance, &a.triangle_provenance,
    ))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: cr_w16i OP INPUT COPIES SAMPLES [PARAM ...]");
        std::process::exit(2);
    }
    let op = args[1].as_str();
    let input = args[2].clone();
    let copies: usize = args[3].parse().unwrap();
    let n: usize = args[4].parse().unwrap();
    let params = &args[5..];
    assert_eq!(copies, 1, "COPIES = 1 only in this group");
    let threads = rayon::current_num_threads();
    let variant = |default: &str| params.iter().find(|p| !p.ends_with(".sfp")).cloned().unwrap_or(default.into());
    let extra_inputs: Vec<String> = params.iter().filter(|p| p.ends_with(".sfp")).cloned().collect();

    let (timing, output, pjson): (Timing, String, String) = match op {
        "binary-graph" | "arrangement" => {
            let a = read_sfp(&input);
            let b = read_sfp(&extra_inputs[0]);
            let var = variant("prepared");
            let pj = format!("\"b\":\"{}\",\"variant\":\"{var}\"", extra_inputs[0]);
            if op == "binary-graph" {
                let opts = IntersectionOptions::default();
                let (t, r) = if var == "oneshot" {
                    measure(n, || trace_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), opts).unwrap())
                } else {
                    let (ca, cb) = (MeshCollider::new(&a), MeshCollider::new(&b));
                    measure(n, || ca.identity().trace_intersection(cb.identity(), opts).unwrap())
                };
                let o = graph_counts(r.points.len(), r.segments.len(), &r.paths, r.junctions.len(), r.point_contacts.len(), r.coplanar_overlaps.len());
                (t, o, pj)
            } else {
                let opts = ArrangementOptions::default();
                let (t, r) = if var == "oneshot" {
                    measure(n, || arrange_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), opts).unwrap())
                } else {
                    let (ca, cb) = (MeshCollider::new(&a), MeshCollider::new(&b));
                    measure(n, || ca.identity().arrange_intersection(cb.identity(), opts).unwrap())
                };
                let o = format!(
                    "{},{},\"total_vertices\":{},\"total_triangles\":{}",
                    arranged_counts("a_", &r.a),
                    arranged_counts("b_", &r.b),
                    r.a.mesh.vertex_count() + r.b.mesh.vertex_count(),
                    r.a.mesh.triangle_count() + r.b.mesh.triangle_count()
                );
                (t, o, pj)
            }
        }
        "self-graph" | "self-arrangement" => {
            let s = read_sfp(&input);
            let var = variant("prepared");
            let pj = format!("\"variant\":\"{var}\"");
            if op == "self-graph" {
                let opts = IntersectionOptions::default();
                let (t, r) = if var == "oneshot" {
                    measure(n, || MeshCollider::new(&s).trace_self_intersection(Mat4::IDENTITY, opts).unwrap())
                } else {
                    let c = MeshCollider::new(&s);
                    measure(n, || c.trace_self_intersection(Mat4::IDENTITY, opts).unwrap())
                };
                let o = graph_counts(r.points.len(), r.segments.len(), &r.paths, r.junctions.len(), r.point_contacts.len(), r.coplanar_overlaps.len());
                (t, o, pj)
            } else {
                let opts = ArrangementOptions::default();
                let (t, r) = if var == "oneshot" {
                    measure(n, || MeshCollider::new(&s).arrange_self_intersection(Mat4::IDENTITY, opts).unwrap())
                } else {
                    let c = MeshCollider::new(&s);
                    measure(n, || c.arrange_self_intersection(Mat4::IDENTITY, opts).unwrap())
                };
                let welded: usize = r.contact_vertex_equivalence.iter().map(|g| g.len() - 1).sum();
                let o = format!(
                    "{},\"contact_equivalence_groups\":{},\"vertices_after_contact_weld\":{}",
                    arranged_counts("", &r.arranged),
                    r.contact_vertex_equivalence.len(),
                    r.arranged.mesh.vertex_count() - welded
                );
                (t, o, pj)
            }
        }
        "nary-graph" => {
            let mut meshes = vec![read_sfp(&input)];
            for p in &extra_inputs {
                meshes.push(read_sfp(p));
            }
            let pj = format!("\"inputs\":{}", meshes.len());
            let opts = NaryIntersectionOptions::default();
            let (t, r) = measure(n, || {
                let inst: Vec<MeshInstance<'_>> = meshes.iter().map(MeshInstance::new).collect();
                trace_nary_mesh_intersection(&inst, opts).unwrap()
            });
            let o = graph_counts(r.points.len(), r.segments.len(), &r.paths, r.junctions.len(), r.point_contacts.len(), r.coplanar_overlaps.len());
            (t, o, pj)
        }
        "outer-shell" => {
            let s = read_sfp(&input);
            let var = variant("nonzero");
            let fill = if var == "parity" { OuterShellFillRule::Parity } else { OuterShellFillRule::NonZeroWinding };
            let sem = OuterShellSemantics { fill_rule: fill, boundary: OuterShellBoundarySelection::RegularizedBoundary };
            let pj = format!("\"fill_rule\":\"{var}\",\"boundary\":\"regularized\"");
            let (t, r) = measure(n, || extract_outer_shell(&s, sem, OuterShellOptions::default()).unwrap());
            let (area, vol) = area_volume(&r.mesh);
            let c = r.report.certification;
            let o = format!(
                "\"vertices\":{},\"triangles\":{},\"area\":{area},\"signed_volume\":{vol},\"selected_atomic_facets\":{},\"discarded_atomic_facets\":{},\"closed_oriented_two_manifold\":{},\"self_intersection_free\":{}",
                r.mesh.vertex_count(),
                r.mesh.triangle_count(),
                r.report.selected_atomic_facets,
                r.report.discarded_atomic_facets,
                c.closed_oriented_two_manifold,
                c.globally_self_intersection_free
            );
            (t, o, pj)
        }
        "domains" => {
            let m = read_sfp(&input);
            let (t, r) = measure(n, || decompose_mesh_domains(&m, MeshDomainOptions::default()).unwrap());
            let d = r.diagnostics();
            let count = r.domain_count();
            let mut side_counts: Vec<usize> = (0..count).map(|i| r.side_count(i).unwrap_or(0)).collect();
            side_counts.sort_unstable();
            // Area-weighted check: faces whose two sides lie in the same domain.
            let same = (0..m.triangle_count() as u32)
                .filter(|&f| r.domain_of(f, DomainFaceSide::Forward) == r.domain_of(f, DomainFaceSide::Reversed))
                .count();
            let o = format!(
                "\"domains\":{count},\"outer_domain\":{},\"side_counts_sorted\":{:?},\"faces_same_domain_both_sides\":{same},\"non_manifold_edges\":{},\"boundary_edges\":{},\"connected_bundles\":{},\"nesting_merges\":{},\"manifold_edge_fragments\":{}",
                r.outer_domain().map_or("null".to_string(), |d| d.to_string()),
                side_counts,
                d.non_manifold_edges,
                d.boundary_edges,
                d.connected_bundles,
                d.nesting_merges,
                d.manifold_edge_fragments
            );
            (t, o, String::from("\"options\":\"default\""))
        }
        "graph-breaks" => {
            // Diagnostic (not timed): open-path endpoints of the binary graph
            // that coincide geometrically, with the source triangles involved.
            let a = read_sfp(&input);
            let b = read_sfp(&extra_inputs[0]);
            let r = trace_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), IntersectionOptions::default()).unwrap();
            let mut degree = vec![0usize; r.points.len()];
            for s in &r.segments {
                for p in s.points {
                    degree[p as usize] += 1;
                }
            }
            let ends: Vec<usize> = (0..r.points.len()).filter(|&p| degree[p] == 1).collect();
            let mut reported = 0;
            for (i, &p) in ends.iter().enumerate() {
                for &q in &ends[i + 1..] {
                    let (x, y) = (r.points[p].position, r.points[q].position);
                    let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt();
                    if d < 1e-6 && reported < 3 {
                        reported += 1;
                        println!("break d={d:e}");
                        for point in [p, q] {
                            let pt = &r.points[point];
                            println!("  point {point} {:?} {:?}", pt.feature_a, pt.feature_b);
                            for o in &pt.occurrences {
                                let ta = a.triangles()[o.pair.triangle_a as usize];
                                let tb = b.triangles()[o.pair.triangle_b as usize];
                                println!(
                                    "    pair {:?} A{:?}={:?} B{:?}={:?}",
                                    o.pair,
                                    ta,
                                    ta.map(|v| a.vertices()[v as usize]),
                                    tb,
                                    tb.map(|v| b.vertices()[v as usize])
                                );
                            }
                        }
                    }
                }
            }
            println!("{{\"points\":{},\"segments\":{},\"paths\":{},\"open_ends\":{}}}", r.points.len(), r.segments.len(), r.paths.len(), ends.len());
            return;
        }
        "pair-dump" => {
            // Diagnostic: graph points of every segment from one source pair
            // (PARAMS: B.sfp TRIANGLE_A TRIANGLE_B).
            let a = read_sfp(&input);
            let b = read_sfp(&extra_inputs[0]);
            let nums: Vec<u32> = params.iter().filter_map(|p| p.parse().ok()).collect();
            let (ta, tb) = (nums[0], nums[1]);
            let r = trace_mesh_intersection(MeshInstance::new(&a), MeshInstance::new(&b), IntersectionOptions::default()).unwrap();
            println!("A {ta} {:?} = {:?}", a.triangles()[ta as usize], a.triangles()[ta as usize].map(|v| a.vertices()[v as usize]));
            println!("B {tb} {:?} = {:?}", b.triangles()[tb as usize], b.triangles()[tb as usize].map(|v| b.vertices()[v as usize]));
            for (i, s) in r.segments.iter().enumerate() {
                if s.source_pairs.iter().any(|p| p.triangle_a == ta || p.triangle_b == tb) {
                    println!("segment {i} {:?} pairs {:?}", s.points, s.source_pairs);
                    for p in s.points {
                        let pt = &r.points[p as usize];
                        let f = pt.position.map(|c| c as f32);
                        println!("  point {p} {:?} {:?} {:?} f32 {:?}", pt.feature_a, pt.feature_b, pt.position, f);
                    }
                }
            }
            return;
        }
        "hash-check" => {
            let a = read_sfp(&input);
            let b = read_sfp(&extra_inputs[0]);
            let soup = read_sfp(&extra_inputs[1]);
            let (a, b) = (MeshInstance::new(&a), MeshInstance::new(&b));
            let graph = trace_mesh_intersection(a, b, IntersectionOptions::default()).unwrap();
            let binary = arrange_mesh_intersection(a, b, ArrangementOptions::default()).unwrap();
            let self_arranged = MeshCollider::new(&soup)
                .arrange_self_intersection(Mat4::IDENTITY, ArrangementOptions::default()).unwrap();
            println!("{}", serde_json::json!({
                "threads": threads, "graph": digest(&graph),
                "binary_a": arranged_digest(&binary.a), "binary_b": arranged_digest(&binary.b),
                "self": arranged_digest(&self_arranged.arranged),
                "self_equivalence": digest(&self_arranged.contact_vertex_equivalence),
                "binary_a_geometry": geometry_digest(&binary.a),
                "binary_b_geometry": geometry_digest(&binary.b),
                "self_geometry": geometry_digest(&self_arranged.arranged),
            }));
            return;
        }
        "weld-arranged" => {
            let s = read_sfp(&input);
            let r = MeshCollider::new(&s)
                .arrange_self_intersection(Mat4::IDENTITY, ArrangementOptions::default())
                .unwrap();
            let m = &r.arranged.mesh;
            let mut rep: Vec<u32> = (0..m.vertex_count() as u32).collect();
            for g in &r.contact_vertex_equivalence {
                for &v in &g[1..] {
                    rep[v as usize] = g[0];
                }
            }
            let mut remap = vec![u32::MAX; m.vertex_count()];
            let mut verts = Vec::new();
            for (i, &r0) in rep.iter().enumerate() {
                if r0 as usize == i {
                    remap[i] = verts.len() as u32;
                    verts.push(m.vertices()[i]);
                }
            }
            let tris: Vec<[u32; 3]> = m.triangles().iter().map(|t| t.map(|v| remap[rep[v as usize] as usize])).collect();
            write_sfp(&extra_inputs[0], &verts, &tris);
            println!("{{\"welded_vertices\":{},\"triangles\":{},\"groups\":{}}}", verts.len(), tris.len(), r.contact_vertex_equivalence.len());
            return;
        }
        _ => {
            eprintln!("unknown op {op}");
            std::process::exit(2);
        }
    };
    if let Ok(path) = std::env::var("W16_DUMP") {
        std::fs::write(&path, format!("{{{output}}}")).expect("dump");
    }
    let s = &timing.samples;
    let tail = if s.len() >= 500 { format!("\"p99_ms\":{},\"tail\":\"p99\"", q(s, 0.99)) } else { format!("\"p99_ms\":null,\"tail\":\"max\"") };
    println!(
        "{{\"library\":\"crater\",\"version\":\"{}\",\"lane\":\"cpu-only\",\"op\":\"{op}\",\"input\":\"{}\",\"copies\":{copies},\"params\":{{{pjson}}},\"threads\":{threads},\"one_hit_ms\":{},\"warmups\":{},\"n\":{},\"median_ms\":{},\"p95_ms\":{},{tail},\"max_ms\":{},\"samples_ms\":{:?},\"output\":{{{output}}}}}",
        std::env::var("ISECT_VERSION").unwrap_or_else(|_| "crater-mesh w16".into()),
        input.replace('\\', "/"),
        timing.one_hit,
        timing.warmups,
        s.len(),
        q(s, 0.5),
        q(s, 0.95),
        q(s, 1.0),
        s
    );
}
