#[cfg(feature = "gpu-core")]
pub(crate) struct ResidentSolidGeometry {
    pub words: Vec<u32>,
    pub points: u32,
    pub frames: u32,
    pub single_frame: bool,
    pub screen_slack: Option<f32>,
}

#[cfg(feature = "gpu-core")]
impl PreparedOrientedBounds {
    /// Serialize source geometry and the candidate directions. Extrema, support
    /// witnesses and the winning frame are determined by the device.
    pub(crate) fn resident_solid_geometry(
        &self,
        method: BoundsMethod,
    ) -> OrientedBoundsResult<Option<ResidentSolidGeometry>> {
        let mut candidates = match method {
            BoundsMethod::HullFacetFrames(options) => {
                let Some(frames) = self.facet_frame_candidates(options)? else {
                    return Ok(None);
                };
                #[cfg(target_arch = "wasm32")]
                if options.execution == FacetFrameExecution::Parallel {
                    return Err(OrientedBoundsError::ParallelUnavailable);
                }
                frames
            }
            _ => Vec::new(),
        };
        if self.dimension != BoundsDimension::Solid {
            return Ok(None);
        }
        let single_frame = !matches!(method, BoundsMethod::HullFacetFrames(_));
        reserve_exact(
            &mut candidates,
            if single_frame { 1 } else { 2 },
            "resident box frames",
        )?;
        if method != BoundsMethod::PrincipalAxes {
            candidates.push(FrameCandidate {
                axes: identity_axes(),
                provenance: FrameProvenance::WorldAxes,
            });
        }
        if method != BoundsMethod::AxisAligned {
            candidates.push(FrameCandidate {
                axes: principal_axes(self.covariance),
                provenance: FrameProvenance::PrincipalAxes,
            });
        }
        // A smaller index is the CPU tie-break after equal volume and area.
        candidates.sort_unstable_by(|a, b| {
            compare_axes(a.axes, b.axes)
                .then_with(|| compare_provenance(a.provenance, b.provenance))
        });
        let seed = candidates
            .iter()
            .position(|c| c.provenance == FrameProvenance::PrincipalAxes)
            .unwrap_or(0);
        let hull = if single_frame {
            &[][..]
        } else {
            self.hull
                .get()
                .expect("candidate generation initializes the hull")
                .as_ref()
                .map_err(Clone::clone)?
                .vertices()
        };
        // The source references, frame table offsets and all storage accesses
        // in the shader are u32 word indices.
        let word_count = 10u64
            + 3 * (self.points.len() as u64 + hull.len() as u64)
            + 22 * candidates.len() as u64;
        let count =
            u32::try_from(word_count).map_err(|_| OrientedBoundsError::CandidateCountOverflow)?;
        let mut words = Vec::new();
        reserve_exact(&mut words, count as usize, "resident box source words")?;
        words.extend([
            self.points.len() as u32,
            hull.len() as u32,
            candidates.len() as u32,
            seed as u32,
        ]);
        let wide = |x: f64| [x.to_bits() as u32, (x.to_bits() >> 32) as u32];
        for x in self.anchor {
            words.extend(wide(x));
        }
        for point in &self.points {
            words.extend(point.map(f32::to_bits));
        }
        let mut radius_squared = 0.0_f64;
        for &point in hull {
            let offset = sub(point.map(f64::from), self.anchor);
            radius_squared = radius_squared.max(dot(offset, offset));
            words.extend(offset.map(|x| (x as f32).to_bits()));
        }
        let radius = radius_squared.sqrt();
        // CPU-verified f32 intervals are optional. Outside the finite
        // screening range the device evaluates every candidate exactly.
        let screen_slack = (radius <= 1.0e12).then(|| {
            let slack =
                12.0 * 2.0_f64.powi(-24) * radius * (1.0 + 2.0_f64.powi(-20)) + 2.0_f64.powi(-118);
            (slack as f32).next_up()
        });
        let frames = candidates.len() as u32;
        for candidate in candidates {
            for x in candidate.axes.into_iter().flatten() {
                words.extend(wide(x));
            }
            let (kind, facet, a, b) = provenance_key(candidate.provenance);
            words.extend([u32::from(kind), facet, a as u32, b as u32]);
        }
        debug_assert_eq!(words.len(), count as usize);
        Ok(Some(ResidentSolidGeometry {
            words,
            points: self.points.len() as u32,
            frames,
            single_frame,
            screen_slack,
        }))
    }
}
