// Rigid and similarity runs: no point-to-plane rows, so the closest-point
// kernel's triangle stands (`gpu_registration_ties.wgsl` replaces this for
// point-to-plane runs; `plane_normals` is not built here).
const TIE_LANES: u32 = 1u;
const TIE_SLOTS: u32 = 256u;

fn cpu_closest_triangle_lanes(i: u32, live: bool, slot: u32, lane: u32) -> u32 {
    if live {
        return closest_triangles[i];
    }
    return 0u;
}
