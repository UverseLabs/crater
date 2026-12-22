// Each workgroup owns one independent ordered report reduction. Its source
// iteration and binary64 addition order match the scalar report.
@compute @workgroup_size(1)
fn report_ordered_totals(@builtin(workgroup_id) group: vec3<u32>) {
    if history[9] == 0u { return; }
    let field = group.x;
    var total = ZERO;
    var maximum = ZERO;
    if field == 0u {
        for (var i = 0u; i < history[1]; i++) {
            let cost = event_double(16u + 8u * i + 6u);
            if u64_lt(maximum, cost) { maximum = cost; }
            total = f64_add(total, cost);
        }
        write_double(34u, maximum);
        write_double(36u, total);
    } else if field == 1u {
        for (var i = 0u; i < cfg.vertices; i++) {
            let distance = scratch_double(12u * cfg.faces + 2u * i);
            if u64_lt(maximum, distance) { maximum = distance; }
            total = f64_add(total, f64_mul(distance, distance));
        }
        write_double(38u, maximum);
        write_double(40u, f64_sqrt(f64_div(total, f64_from_u32(cfg.vertices))));
    } else {
        let side = (field - 2u) % 2u;
        let component = (field - 2u) / 2u;
        let faces = select(cfg.faces, history[9], side == 1u);
        for (var i = 0u; i < faces; i++) {
            let offset = 6u * (side * cfg.faces + i) + 2u * component;
            total = f64_add(total, scratch_double(offset));
        }
        write_double(34u + 2u * (field + 2u), total);
    }
}
