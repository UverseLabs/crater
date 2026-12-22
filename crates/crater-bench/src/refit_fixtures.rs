//! Small analytical deformation streams. Correctness fixtures, not performance
//! workloads; isolated edits and return-to-base frames are intentional.

use crater::{Mesh, Ray, Vec3};

pub type VertexUpdates = Vec<(u32, [f32; 3])>;
pub struct RefitFixture {
    pub mesh: Mesh,
    pub rays: Vec<(Ray, f32)>,
    pub frames: Vec<VertexUpdates>,
    pub distances: Vec<Vec<Option<f32>>>,
}

pub fn fixture(name: &str) -> Result<RefitFixture, String> {
    let padded = name.ends_with("-padded");
    match name {
        "box" | "box-padded" => box_fixture(padded),
        "soup" | "soup-padded" => soup_fixture(padded),
        "endpoints" => endpoint_fixture(),
        _ => Err("fixture must be box, box-padded, soup, soup-padded, or endpoints".into()),
    }
}

fn ray(origin: [f32; 3], direction: [f32; 3]) -> (Ray, f32) {
    (
        Ray::from_normalized(Vec3::from(origin), Vec3::from(direction)).unwrap(),
        8.0,
    )
}

// Public BoolCompute and native Trueform TREE queries include [0, maximum].
// MeshLib's native rayMeshIntersect excludes both endpoints. These are
// analytical public-contract expectations, NOT a vendor-specific oracle.
fn endpoint_fixture() -> Result<RefitFixture, String> {
    let base = vec![[-2., -2., -1.], [2., -2., -1.], [0., 2., -1.]];
    let delta = f32::from_bits(0x3580_0000); // Exactly 2^-20.
    let beyond_maximum = f32::from_bits(0x4100_0001); // next_up(8).
    let origins = [0., -8., -4., delta, -beyond_maximum, 1. + delta, -7., 1.];
    let rays = origins.map(|z| ray([0., 0., z], [0., 0., 1.])).to_vec();
    let frames = [0., 1., 0.]
        .map(|z| {
            base.iter()
                .enumerate()
                .map(|(id, p)| (id as u32, [p[0], p[1], z]))
                .collect()
        })
        .to_vec();
    let at_zero = vec![
        Some(0.),
        Some(8.),
        Some(4.),
        None,
        None,
        None,
        Some(7.),
        None,
    ];
    let at_one = vec![
        Some(1.),
        None,
        Some(5.),
        Some(1. - delta),
        None,
        None,
        Some(8.),
        Some(0.),
    ];
    Ok(RefitFixture {
        mesh: Mesh::new(base, vec![[0, 1, 2]]).map_err(|e| e.to_string())?,
        rays,
        frames,
        distances: vec![at_zero.clone(), at_one, at_zero],
    })
}

fn box_fixture(padded: bool) -> Result<RefitFixture, String> {
    let base = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 1., 1.],
        [0., 1., 1.],
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let mut points = base.clone();
    let mut triangles = faces.clone();
    if padded {
        for copy in 1..=4 {
            points.extend(base.iter().map(|p| [p[0] + (16 * copy) as f32, p[1], p[2]]));
            triangles.extend(faces.iter().map(|face| face.map(|id| id + 8 * copy)));
        }
    }
    let frames = [(4, 3.), (4, 2.), (0, -1.), (4, 1.), (0, 0.)]
        .map(|(start, z)| {
            (start..start + 4)
                .map(|id| (id, [base[id as usize][0], base[id as usize][1], z]))
                .collect()
        })
        .to_vec();
    let rays = vec![
        ray([0.25, 0.375, 5.], [0., 0., -1.]),
        ray([0.25, 0.375, -3.], [0., 0., 1.]),
        ray([-2., 0.25, 1.5], [1., 0., 0.]),
        ray([-2., 0.25, -0.5], [1., 0., 0.]),
        ray([2., 0.375, 5.], [0., 0., -1.]),
        ray([0.25, 0.375, 10.5], [0., 0., -1.]),
    ];
    let distances = vec![
        vec![Some(2.), Some(3.), Some(2.), None, None, Some(7.5)],
        vec![Some(3.), Some(3.), Some(2.), None, None, None],
        vec![Some(3.), Some(2.), Some(2.), Some(2.), None, None],
        vec![Some(4.), Some(2.), None, Some(2.), None, None],
        vec![Some(4.), Some(3.), None, None, None, None],
    ];
    Ok(RefitFixture {
        mesh: Mesh::new(points, triangles).map_err(|e| e.to_string())?,
        rays,
        frames,
        distances,
    })
}

fn soup_fixture(padded: bool) -> Result<RefitFixture, String> {
    let base = vec![
        [-1., -1., 0.],
        [1., -1., 0.],
        [0., 1., 0.],
        [0., -3., 0.],
        [3., -1., 1.],
        [5., -1., 1.],
        [4., 1., 1.],
        [8., 8., 8.],
    ];
    let mut points = base.clone();
    let mut triangles = vec![
        [0, 1, 2],
        [0, 1, 2],
        [2, 1, 0],
        [1, 0, 3],
        [0, 0, 1],
        [4, 5, 6],
    ];
    if padded {
        for k in 0..20 {
            points.extend([
                [16. + (2 * k) as f32, 0., 0.],
                [17. + (2 * k) as f32, 0., 0.],
                [16. + (2 * k) as f32, 1., 0.],
            ]);
            triangles.push([8 + 3 * k, 9 + 3 * k, 10 + 3 * k]);
        }
    }
    let mut frames: Vec<VertexUpdates> =
        [(0, 4, 2.), (0, 4, 1.), (4, 7, 3.), (0, 4, 0.), (4, 7, 1.)]
            .map(|(start, end, z)| {
                (start..end)
                    .map(|id| (id, [base[id as usize][0], base[id as usize][1], z]))
                    .collect()
            })
            .to_vec();
    frames.push(vec![(7, [16.25, 0.25, 5.])]);
    let rays = vec![
        ray([0., -0.25, 6.], [0., 0., -1.]),
        ray([0., -2., 6.], [0., 0., -1.]),
        ray([4., -0.25, 6.], [0., 0., -1.]),
        ray([2., -0.25, 6.], [0., 0., -1.]),
        ray([0., -0.25, 9.5], [0., 0., -1.]),
        ray([4., -0.25, 10.5], [0., 0., -1.]),
        ray([0., -0.25, -7.5], [0., 0., 1.]),
        ray([8., 8., 12.], [0., 0., -1.]),
        ray([16.25, 0.25, 6.], [0., 0., -1.]),
    ];
    let static_hit = padded.then_some(6.);
    let distances = vec![
        vec![
            Some(4.),
            Some(4.),
            Some(5.),
            None,
            Some(7.5),
            None,
            None,
            None,
            static_hit,
        ],
        vec![
            Some(5.),
            Some(5.),
            Some(5.),
            None,
            None,
            None,
            None,
            None,
            static_hit,
        ],
        vec![
            Some(5.),
            Some(5.),
            Some(3.),
            None,
            None,
            Some(7.5),
            None,
            None,
            static_hit,
        ],
        vec![
            Some(6.),
            Some(6.),
            Some(3.),
            None,
            None,
            Some(7.5),
            Some(7.5),
            None,
            static_hit,
        ],
        vec![
            Some(6.),
            Some(6.),
            Some(5.),
            None,
            None,
            None,
            Some(7.5),
            None,
            static_hit,
        ],
        vec![
            Some(6.),
            Some(6.),
            Some(5.),
            None,
            None,
            None,
            Some(7.5),
            None,
            static_hit,
        ],
    ];
    Ok(RefitFixture {
        mesh: Mesh::new(points, triangles).map_err(|e| e.to_string())?,
        rays,
        frames,
        distances,
    })
}
