use crate::bvh::morton_expand_10;

const EMPTY: [[f32; 4]; 2] = [[f32::INFINITY; 4], [f32::NEG_INFINITY; 4]];

/// Input-only spatial order for the device's exact traversal. The GPU stores
/// and reports original row IDs, independently of the Morton order.
pub(super) struct CloudIndex {
    pub(super) positions: Vec<[u32; 4]>,
    pub(super) lex: Vec<u32>,
    pub(super) boxes: Vec<[[f32; 4]; 2]>,
    pub(super) ids: Vec<u32>,
}

impl CloudIndex {
    pub(super) fn new(points: &[[f32; 3]]) -> Option<Self> {
        let n = points.len();
        let leaves = n.div_ceil(16).checked_next_power_of_two()?;
        let mut positions = Vec::new();
        positions.try_reserve_exact(n).ok()?;
        let mut root = EMPTY;
        for &p in points {
            // Portable WGSL may flush subnormal arithmetic. Preserve the
            // original host route for these rows and for input-policy cases.
            if p.iter()
                .any(|v| !v.is_finite() || v.abs() > 65536.0 || v.is_subnormal())
            {
                return None;
            }
            let bits = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            positions.push([bits[0], bits[1], bits[2], 0]);
            for k in 0..3 {
                root[0][k] = root[0][k].min(p[k]);
                root[1][k] = root[1][k].max(p[k]);
            }
        }
        let mut lex = Vec::new();
        lex.try_reserve_exact(n).ok()?;
        lex.extend(0..u32::try_from(n).ok()?);
        lex.sort_unstable_by(|&a, &b| {
            let order = (0..3).map(|k| {
                f32::from_bits(positions[a as usize][k])
                    .total_cmp(&f32::from_bits(positions[b as usize][k]))
            });
            order
                .into_iter()
                .find(|ord| !ord.is_eq())
                .unwrap_or_else(|| a.cmp(&b))
        });
        if lex
            .windows(2)
            .any(|p| positions[p[0] as usize] == positions[p[1] as usize])
        {
            return None;
        }
        let mut morton = Vec::new();
        morton.try_reserve_exact(n).ok()?;
        for (id, p) in points.iter().enumerate() {
            let mut key = 0;
            for k in 0..3 {
                let lo = f64::from(root[0][k]);
                let extent = f64::from(root[1][k]) - lo;
                // A dimension of zero extent contributes no Morton bits.
                let cell = if extent == 0.0 {
                    0
                } else {
                    (((f64::from(p[k]) - lo) / extent * 1024.0) as u32).min(1023)
                };
                key |= morton_expand_10(cell) << k;
            }
            morton.push((key, id as u32));
        }
        morton.sort_unstable();
        let mut ids = Vec::new();
        ids.try_reserve_exact(n).ok()?;
        ids.extend(morton.into_iter().map(|(_, id)| id));
        let mut boxes = Vec::new();
        boxes.try_reserve_exact(2 * leaves).ok()?;
        boxes.resize(2 * leaves, EMPTY);
        for (box_, group) in boxes[leaves..].iter_mut().zip(ids.chunks(16)) {
            for &id in group {
                for (k, &value) in points[id as usize].iter().enumerate() {
                    box_[0][k] = box_[0][k].min(value);
                    box_[1][k] = box_[1][k].max(value);
                }
            }
        }
        for i in (1..leaves).rev() {
            for k in 0..3 {
                boxes[i][0][k] = boxes[2 * i][0][k].min(boxes[2 * i + 1][0][k]);
                boxes[i][1][k] = boxes[2 * i][1][k].max(boxes[2 * i + 1][1][k]);
            }
        }
        // Match the 16-byte WGSL vector stride and keep padding deterministic.
        for box_ in &mut boxes {
            box_[0][3] = 0.0;
            box_[1][3] = 0.0;
        }
        Some(Self {
            positions,
            lex,
            boxes,
            ids,
        })
    }
}
