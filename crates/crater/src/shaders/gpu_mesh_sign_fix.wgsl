// Writes the host-decided signed `w` of exact-containment fixes into the
// resident closest-point rows (16-byte rows, `w` is the fourth word).
// `fixes` holds (query index, signed `w` bits) pairs, exactly sized.

@group(0) @binding(0) var<storage, read> fixes: array<u32>;
@group(0) @binding(1) var<storage, read_write> rows: array<u32>;

@compute @workgroup_size(64)
fn apply_sign_fixes(@builtin(global_invocation_id) id: vec3<u32>) {
    let fix = id.x;
    if fix >= arrayLength(&fixes) / 2u {
        return;
    }
    let row = fixes[2u * fix];
    rows[4u * row + 3u] = fixes[2u * fix + 1u];
}
