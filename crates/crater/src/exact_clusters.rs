//! Per-mesh cluster graph for the exact surface Boolean's classification
//! (see `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`, Section 11).
//!
//! The exact classification labels every connected component of "source
//! surface minus the triangles the other operand touches" by one exact ray.
//! Without precomputation that needs a union over the vertices of every
//! untouched triangle on every call, which dominates at millions of
//! triangles. This structure is built once per mesh (at prepare time) and
//! partitions the triangles into small clusters that are each connected
//! through shared vertices. A cluster without an affected triangle is one
//! node of the per-call union; only the clusters that the seam reaches are
//! expanded to their vertices. The partition is purely combinatorial (mesh
//! indices); the spatial order only makes clusters compact, so the
//! classification decisions are exactly those of the vertex union.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::Mesh;

/// Meshes below this triangle count classify with the plain vertex union.
/// The union walks every untouched triangle on every call; from a few
/// thousand triangles that walk is a visible part of a small Boolean
/// (`EXACT_BOOLEAN_DESIGN.md`, Section 22).
pub(crate) const EXACT_CLUSTER_MIN_TRIANGLES: usize = 4_096;
/// Target triangle count of one Morton chunk (a cluster is a connected part
/// of one chunk).
const EXACT_CLUSTER_FACES: usize = 256;

pub(crate) struct ExactClusters {
    pub triangle_count: usize,
    pub vertex_count: usize,
    /// Cluster of every triangle.
    pub face_cluster: Vec<u32>,
    /// Triangles of every cluster (CSR).
    pub face_offsets: Vec<u32>,
    pub faces: Vec<u32>,
    /// Home cluster of every vertex (the least cluster among its triangles,
    /// `u32::MAX` for an unreferenced vertex) and the vertex's index among
    /// that cluster's homed vertices, side by side (one cache line per
    /// lookup).
    pub vertex_home: Vec<[u32; 2]>,
    /// Vertices homed in every cluster (CSR, ascending vertex order).
    pub home_offsets: Vec<u32>,
    pub home_vertices: Vec<u32>,
    /// `(vertex, cluster)` for every vertex used by a triangle of a cluster
    /// other than its home, grouped by the vertex's home cluster (CSR).
    pub foreign_offsets: Vec<u32>,
    pub foreign: Vec<(u32, u32)>,
    /// Distinct unordered cluster pairs that share a vertex.
    pub links: Vec<(u32, u32)>,
}

impl ExactClusters {
    pub(crate) fn cluster_count(&self) -> usize {
        self.face_offsets.len() - 1
    }

    pub(crate) fn faces_of(&self, cluster: u32) -> &[u32] {
        let start = self.face_offsets[cluster as usize] as usize;
        let end = self.face_offsets[cluster as usize + 1] as usize;
        &self.faces[start..end]
    }

    pub(crate) fn home_count(&self, cluster: u32) -> u32 {
        self.home_offsets[cluster as usize + 1] - self.home_offsets[cluster as usize]
    }

    pub(crate) fn foreign_of(&self, cluster: u32) -> &[(u32, u32)] {
        let start = self.foreign_offsets[cluster as usize] as usize;
        let end = self.foreign_offsets[cluster as usize + 1] as usize;
        &self.foreign[start..end]
    }

    /// Whether this structure was built for `mesh` (index counts match).
    pub(crate) fn matches(&self, mesh: &Mesh) -> bool {
        self.triangle_count == mesh.triangle_count() && self.vertex_count == mesh.vertex_count()
    }

    pub(crate) fn byte_size(&self) -> usize {
        (self.face_cluster.len()
            + self.face_offsets.len()
            + self.faces.len()
            + self.vertex_home.len() * 2
            + self.home_offsets.len()
            + self.home_vertices.len()
            + self.foreign_offsets.len())
            * std::mem::size_of::<u32>()
            + (self.foreign.len() + self.links.len()) * std::mem::size_of::<(u32, u32)>()
    }

    /// Builds the cluster graph, or `None` below the size threshold or when
    /// a triangle references a missing vertex.
    pub(crate) fn build(mesh: &Mesh) -> Option<Self> {
        Self::build_with(mesh, EXACT_CLUSTER_MIN_TRIANGLES, chunk_faces())
    }

    /// [`Self::build`] with an explicit size threshold and chunk size.
    pub(crate) fn build_with(mesh: &Mesh, min_triangles: usize, chunk_faces: usize) -> Option<Self> {
        let triangle_count = mesh.triangle_count();
        let vertex_count = mesh.vertex_count();
        if triangle_count < min_triangles
            || triangle_count == 0
            || u32::try_from(triangle_count).is_err()
            || u32::try_from(vertex_count).is_err()
        {
            return None;
        }
        let triangles = mesh.triangles();
        if triangles
            .iter()
            .any(|triangle| triangle.iter().any(|&vertex| vertex as usize >= vertex_count))
        {
            return None;
        }
        let chunk_faces = chunk_faces.max(1);

        // 1. Morton order of the triangle centroids (local coordinates; only
        //    compactness depends on it).
        let bounds = mesh.bounds();
        let extent = (bounds.max - bounds.min).max(glam::Vec3::splat(f32::MIN_POSITIVE));
        let scale = glam::Vec3::splat(2_097_151.0) / extent;
        let code = |face: usize| -> u64 {
            let [a, b, c] = triangles[face];
            let centroid = (mesh.vertex(a) + mesh.vertex(b) + mesh.vertex(c)) / 3.0;
            let q = ((centroid - bounds.min) * scale)
                .clamp(glam::Vec3::ZERO, glam::Vec3::splat(2_097_151.0));
            spread(q.x as u64) | (spread(q.y as u64) << 1) | (spread(q.z as u64) << 2)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut order: Vec<(u64, u32)> = (0..triangle_count)
            .into_par_iter()
            .map(|face| (code(face), face as u32))
            .collect();
        #[cfg(target_arch = "wasm32")]
        let mut order: Vec<(u64, u32)> = (0..triangle_count)
            .map(|face| (code(face), face as u32))
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        order.par_sort_unstable();
        #[cfg(target_arch = "wasm32")]
        order.sort_unstable();

        // 2. Each chunk of the order splits into its vertex-connected parts.
        let split_chunk = |chunk: &[(u64, u32)]| -> Vec<Vec<u32>> {
            let mut parent: Vec<u32> = (0..chunk.len() as u32).collect();
            fn find(parent: &mut [u32], mut x: u32) -> u32 {
                while parent[x as usize] != x {
                    let grand = parent[parent[x as usize] as usize];
                    parent[x as usize] = grand;
                    x = grand;
                }
                x
            }
            let mut incidences: Vec<(u32, u32)> = Vec::with_capacity(chunk.len() * 3);
            for (index, &(_, face)) in chunk.iter().enumerate() {
                for vertex in triangles[face as usize] {
                    incidences.push((vertex, index as u32));
                }
            }
            incidences.sort_unstable();
            for pair in incidences.windows(2) {
                if pair[0].0 == pair[1].0 {
                    let (ra, rb) = (find(&mut parent, pair[0].1), find(&mut parent, pair[1].1));
                    if ra != rb {
                        parent[ra.max(rb) as usize] = ra.min(rb);
                    }
                }
            }
            let mut part_of_root: Vec<u32> = vec![u32::MAX; chunk.len()];
            let mut parts: Vec<Vec<u32>> = Vec::new();
            for (index, &(_, face)) in chunk.iter().enumerate() {
                let root = find(&mut parent, index as u32) as usize;
                if part_of_root[root] == u32::MAX {
                    part_of_root[root] = parts.len() as u32;
                    parts.push(Vec::new());
                }
                parts[part_of_root[root] as usize].push(face);
            }
            parts
        };
        #[cfg(not(target_arch = "wasm32"))]
        let chunk_parts: Vec<Vec<Vec<u32>>> =
            order.par_chunks(chunk_faces).map(split_chunk).collect();
        #[cfg(target_arch = "wasm32")]
        let chunk_parts: Vec<Vec<Vec<u32>>> = order.chunks(chunk_faces).map(split_chunk).collect();
        drop(order);

        let mut face_offsets: Vec<u32> = Vec::with_capacity(triangle_count / chunk_faces * 2 + 2);
        let mut faces: Vec<u32> = Vec::with_capacity(triangle_count);
        face_offsets.push(0);
        for parts in &chunk_parts {
            for part in parts {
                faces.extend_from_slice(part);
                face_offsets.push(faces.len() as u32);
            }
        }
        drop(chunk_parts);
        let cluster_count = face_offsets.len() - 1;
        let mut face_cluster = vec![0_u32; triangle_count];
        for cluster in 0..cluster_count {
            for &face in &faces[face_offsets[cluster] as usize..face_offsets[cluster + 1] as usize]
            {
                face_cluster[face as usize] = cluster as u32;
            }
        }

        // 3. Home cluster of every vertex: the least cluster among its
        //    triangles (deterministic).
        let mut vertex_home = vec![u32::MAX; vertex_count];
        for (face, triangle) in triangles.iter().enumerate() {
            let cluster = face_cluster[face];
            for &vertex in triangle {
                let home = &mut vertex_home[vertex as usize];
                *home = (*home).min(cluster);
            }
        }
        let mut home_offsets = vec![0_u32; cluster_count + 1];
        for &home in &vertex_home {
            if home != u32::MAX {
                home_offsets[home as usize + 1] += 1;
            }
        }
        for cluster in 0..cluster_count {
            home_offsets[cluster + 1] += home_offsets[cluster];
        }
        let mut cursor = home_offsets.clone();
        let mut home_vertices = vec![0_u32; home_offsets[cluster_count] as usize];
        let mut vertex_local = vec![u32::MAX; vertex_count];
        for (vertex, &home) in vertex_home.iter().enumerate() {
            if home == u32::MAX {
                continue;
            }
            let slot = cursor[home as usize];
            cursor[home as usize] += 1;
            home_vertices[slot as usize] = vertex as u32;
            vertex_local[vertex] = slot - home_offsets[home as usize];
        }

        // 4. Foreign incidences (a vertex used by a cluster other than its
        //    home), grouped by home cluster, and the cluster links.
        let mut foreign: Vec<(u32, u32, u32)> = Vec::new();
        for (face, triangle) in triangles.iter().enumerate() {
            let cluster = face_cluster[face];
            for &vertex in triangle {
                let home = vertex_home[vertex as usize];
                if home != cluster {
                    foreign.push((home, vertex, cluster));
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        foreign.par_sort_unstable();
        #[cfg(target_arch = "wasm32")]
        foreign.sort_unstable();
        foreign.dedup();
        let mut foreign_offsets = vec![0_u32; cluster_count + 1];
        for &(home, _, _) in &foreign {
            foreign_offsets[home as usize + 1] += 1;
        }
        for cluster in 0..cluster_count {
            foreign_offsets[cluster + 1] += foreign_offsets[cluster];
        }
        let mut links: Vec<(u32, u32)> = foreign
            .iter()
            .map(|&(home, _, cluster)| (home.min(cluster), home.max(cluster)))
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        links.par_sort_unstable();
        #[cfg(target_arch = "wasm32")]
        links.sort_unstable();
        links.dedup();
        let foreign = foreign
            .into_iter()
            .map(|(_, vertex, cluster)| (vertex, cluster))
            .collect();

        Some(Self {
            triangle_count,
            vertex_count,
            face_cluster,
            face_offsets,
            faces,
            vertex_home: vertex_home
                .into_iter()
                .zip(vertex_local)
                .map(|(home, local)| [home, local])
                .collect(),
            home_offsets,
            home_vertices,
            foreign_offsets,
            foreign,
            links,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn chunk_faces() -> usize {
    use std::sync::OnceLock;
    static FACES: OnceLock<usize> = OnceLock::new();
    *FACES.get_or_init(|| {
        crate::screen_env::var("CRATER_EXACT_CLUSTER_FACES")
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value >= 8)
            .unwrap_or(EXACT_CLUSTER_FACES)
    })
}

#[cfg(target_arch = "wasm32")]
const fn chunk_faces() -> usize {
    EXACT_CLUSTER_FACES
}

/// Spreads the low 21 bits of `x` to every third bit.
fn spread(mut x: u64) -> u64 {
    x &= 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}
