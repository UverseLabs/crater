struct Layout {
    header_bytes: u32,
    row_width: u32,
    file_bytes: u32,
    words: u32,
}

@group(0) @binding(0) var<uniform> params: Layout;
@group(0) @binding(1) var<storage, read> header: array<u32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> triangles: array<u32>;
@group(0) @binding(4) var<storage, read_write> file: array<u32>;

fn byte_at(offset: u32, vertex_bytes: u32) -> u32 {
    if offset < params.header_bytes {
        return (header[offset / 4u] >> ((offset % 4u) * 8u)) & 255u;
    }
    let body = offset - params.header_bytes;
    if body < vertex_bytes {
        return (positions[body / 4u] >> ((body % 4u) * 8u)) & 255u;
    }
    let face_byte = body - vertex_bytes;
    let column = face_byte % 13u;
    if column == 0u { return 3u; }
    let index = triangles[(face_byte / 13u) * 3u + (column - 1u) / 4u];
    return (index >> (((column - 1u) % 4u) * 8u)) & 255u;
}

@compute @workgroup_size(128)
fn encode_ply(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_width + id.x;
    if word >= params.words { return; }
    let vertices = arrayLength(&positions) / 3u;
    let faces = arrayLength(&triangles) / 3u;
    if word == 0u {
        file[params.words] = params.header_bytes + 12u * vertices + 13u * faces;
        file[params.words + 1u] = vertices;
        file[params.words + 2u] = faces;
    }
    var packed = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        let offset = 4u * word + lane;
        if offset < params.file_bytes {
            packed |= byte_at(offset, 12u * vertices) << (lane * 8u);
        }
    }
    file[word] = packed;
}
