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
var<workgroup> work: array<vec2<u32>, 97>;
var<workgroup> decisions: u32;
var<workgroup> population: u32;
var<workgroup> selected_edge: u32;

const COPY_VALUE: u32 = 0u;
const ADD_VALUE: u32 = 1u;
const PRODUCT_VALUE: u32 = 2u;
const RATIO_VALUE: u32 = 3u;
const TWO: vec2<u32> = vec2<u32>(0x40000000u, 0u);
const FOUR: vec2<u32> = vec2<u32>(0x40100000u, 0u);

fn score_round(pair: vec2<u32>, phase: u32, lane: u32) {
    var dst = NO_EDGE;
    var op = COPY_VALUE;
    var a = F64_ZERO;
    var b = F64_ZERO;
    var round_position = false;
    var clamp_score = false;
    if phase == 0u {
        if lane < 10u {
            let l = 20u * pair.x + 2u * lane;
            let h = 20u * pair.y + 2u * lane;
            a = vec2<u32>(seeded_quadrics[l], seeded_quadrics[l + 1u]);
            b = vec2<u32>(seeded_quadrics[h], seeded_quadrics[h + 1u]);
            dst = lane;
            op = ADD_VALUE;
        } else if lane < 16u {
            let coord = lane - POINT;
            dst = lane;
            a = f64_from_f32_bits(positions[pair[coord / 3u]][coord % 3u]);
        }
    } else if phase == 1u {
        if lane < 10u {
            a = work[lane];
            dst = WEIGHT + lane;
            if lane != 0u && lane != 4u && lane != 7u && lane != 9u {
                a = TWO;
                b = work[lane];
                op = PRODUCT_VALUE;
            }
        } else if lane < 13u {
            dst = VECTOR + lane - 10u;
            a = work[lane + 3u];
            b = f64_neg(work[lane]);
            op = ADD_VALUE;
        } else if lane < 16u {
            dst = lane + 3u;
            a = work[lane - 3u];
            b = work[lane];
            op = ADD_VALUE;
        }
    } else if phase == 2u {
        if lane < 3u {
            dst = POINT + 6u + lane;
            a = work[dst];
            b = vec2<u32>(0x3fe00000u, 0u);
            op = PRODUCT_VALUE;
        } else if lane < 6u {
            dst = SQUARE + lane - 3u;
            a = work[VECTOR + lane - 3u];
            b = a;
            op = PRODUCT_VALUE;
        }
    } else if phase == 3u {
        if lane < 3u {
            dst = POINT + 9u + lane;
            a = work[POINT + 6u + lane];
            round_position = true;
        } else if lane == 3u {
            dst = LENGTH;
            a = work[SQUARE];
            b = work[SQUARE + 1u];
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
                a = work[WEIGHT + term];
                if term != 9u {
                    b = work[base + x[term]];
                    op = PRODUCT_VALUE;
                }
            } else if term != 3u && term != 6u && term != 8u && term != 9u {
                dst = TERM + lane;
                a = work[dst];
                b = work[base + y[term]];
                op = PRODUCT_VALUE;
            }
        } else if lane < count + 3u {
            let axis = lane - count;
            dst = MOMENT + axis;
            if first_pass {
                a = work[POINT + select(12u, 9u, initial) + axis];
                b = f64_neg(work[POINT + axis]);
                op = ADD_VALUE;
            } else {
                a = work[dst];
                b = work[VECTOR + axis];
                op = PRODUCT_VALUE;
            }
        } else if phase == 4u && lane == 43u {
            dst = LENGTH;
            a = work[LENGTH];
            b = work[SQUARE + 2u];
            op = ADD_VALUE;
        }
    } else if phase < 15u || phase >= 23u {
        // Rounds 6..14 and 23..31. Resolve the two physical projections
        // independently while each placement accumulates its score in order.
        let initial = phase < 15u;
        let step = phase - select(23u, 6u, initial);
        if lane < select(1u, 4u, initial) {
            dst = SCORE + select(4u, lane, initial);
            let first = TERM + 10u * lane;
            a = work[select(dst, first, step == 0u)];
            b = work[first + step + 1u];
            op = ADD_VALUE;
            clamp_score = step == 8u;
        } else if lane == 4u && step < 3u && u64_lt(F64_1E_30, work[LENGTH]) {
            dst = select(INNER_T, MID_T, initial);
            if step == 2u {
                a = work[dst];
                b = work[LENGTH];
                op = RATIO_VALUE;
            } else {
                a = work[select(dst, MOMENT, step == 0u)];
                b = work[MOMENT + step + 1u];
                op = ADD_VALUE;
            }
        }
    } else if phase == 15u {
        if lane == 0u {
            decisions = select(1u, 0u, u64_is_zero(work[SCORE]) && !f64_is_neg(work[9u]));
            dst = DELTA;
            a = work[SCORE];
            b = work[SCORE + 1u];
            op = ADD_VALUE;
        } else if lane < 4u {
            dst = DELTA + lane;
            let factors = array<vec2<u32>, 3>(TWO, vec2<u32>(0x40080000u, 0u), FOUR);
            a = factors[lane - 1u];
            b = work[select(SCORE + 2u, SCORE, lane == 2u)];
            op = PRODUCT_VALUE;
        }
    } else if phase == 16u {
        if lane == 0u {
            dst = DELTA;
            a = work[DELTA];
            b = f64_neg(work[DELTA + 1u]);
            op = ADD_VALUE;
        } else if lane == 1u {
            dst = DELTA + 2u;
            a = work[DELTA + 2u];
            b = work[SCORE + 1u];
            op = ADD_VALUE;
        }
    } else if phase == 17u {
        if lane == 0u {
            dst = DELTA;
            a = FOUR;
            b = work[DELTA];
            op = PRODUCT_VALUE;
        } else if lane == 1u {
            dst = DELTA + 2u;
            a = work[DELTA + 2u];
            b = f64_neg(work[DELTA + 3u]);
            op = ADD_VALUE;
        }
    } else if phase == 18u {
        if lane == 0u && decisions != 0u && u64_lt(F64_1E_30, f64_magnitude(work[DELTA])) {
            decisions = 3u;
            dst = STATIONARY;
            a = work[DELTA + 2u];
            b = work[DELTA];
            op = RATIO_VALUE;
        }
    } else if phase == 19u && lane < 3u {
        dst = POINT + 12u + lane;
        a = work[STATIONARY];
        b = work[VECTOR + lane];
        op = PRODUCT_VALUE;
    } else if phase == 20u && lane < 3u {
        dst = POINT + 12u + lane;
        a = work[POINT + lane];
        b = work[dst];
        op = ADD_VALUE;
        round_position = true;
    }
    if dst != NO_EDGE {
        var value = a;
        if op == ADD_VALUE { value = f64_add(a, b); }
        else if op == PRODUCT_VALUE { value = f64_mul(a, b); }
        else if op == RATIO_VALUE {
            let quotient = f64_div(a, b);
            value = alu(OP_CLAMP01, quotient, quotient);
        }
        if round_position { value = alu(OP_ROUND32, value, value); }
        if clamp_score { value = alu(OP_MAX0, value, value); }
        work[dst] = value;
    }
}

fn point_parameter(point: u32) -> vec2<u32> {
    if !u64_lt(F64_1E_30, work[LENGTH]) { return F64_ZERO; }
    if point == 0u {
        let sign = work[VECTOR].x & work[VECTOR + 1u].x & work[VECTOR + 2u].x;
        return vec2<u32>(0x80000000u & sign, 0u);
    }
    if point == 1u { return vec2<u32>(0x3ff00000u, 0u); }
    return work[select(MID_T, INNER_T, point == 4u)];
}

fn store_candidate(id: u32) {
    var chosen = POINT;
    var best = work[SCORE];
    var t = point_parameter(0u);
    if decisions != 0u {
        for (var point = 1u; point <= 4u; point++) {
            if point == 2u || (point == 4u && decisions != 3u) { continue; }
            let coord = POINT + 3u * point;
            if u64_eq(work[coord], F64_NONE) || u64_eq(work[coord + 1u], F64_NONE)
                || u64_eq(work[coord + 2u], F64_NONE) { continue; }
            let cost = work[SCORE + point];
            let parameter = point_parameter(point);
            if u64_lt(cost, best) || (u64_eq(cost, best) && smaller_signed(parameter, t)) {
                chosen = coord;
                best = cost;
                t = parameter;
            }
        }
    }
    let placed = vec4<u32>(f32_bits_from_f64(work[chosen]),
                           f32_bits_from_f64(work[chosen + 1u]),
                           f32_bits_from_f64(work[chosen + 2u]), 0u);
    records[id] = Record(best, work[LENGTH], placed, t);
}

fn score_selected(id: u32, lane: u32) {
    let pair = edges[id].xy;
    for (var phase = 0u; phase < 32u; phase++) {
        if phase == 19u {
            if workgroupUniformLoad(&decisions) != 3u { break; }
        }
        score_round(pair, phase, lane);
        workgroupBarrier();
    }
    if lane == 0u { store_candidate(id); }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn medium_edge_costs(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) dimensions: vec3<u32>,
) {
    if lane == 0u { population = choice[arrayLength(&choice) - 1u]; }
    let stamp = workgroupUniformLoad(&population);
    let generation = stamp & 0xffffu;
    if dimensions.y > 1u {
        let count = stamp >> 16u;
        let list = arrayLength(&choice) - 1u - params.edge_count;
        for (var item = group.y; item < count; item += dimensions.y) {
            if lane == 0u {
                let i = choice[list + item];
                let e = edges[i];
                selected_edge = select(NO_EDGE, i, e.z == 1u && e.w == generation);
            }
            let next = workgroupUniformLoad(&selected_edge);
            if next != NO_EDGE { score_selected(next, lane); }
            storageBarrier();
        }
        return;
    }
    if generation == 0u {
        let first = group.x * 64u;
        for (var i = first; i < min(first + 64u, params.edge_count); i++) {
            if lane == 0u {
                selected_edge = select(NO_EDGE, i, edges[i].z == 1u);
            }
            let next = workgroupUniformLoad(&selected_edge);
            if next != NO_EDGE { score_selected(next, lane); }
        }
    }
    store_group_winner(id.x, lane, group.x);
}
