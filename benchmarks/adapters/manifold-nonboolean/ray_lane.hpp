// Included inside main.cpp's anonymous namespace, after its protocol primitives.
struct ray_query_input {
  std::vector<std::array<float, 7>> rays;
  std::string sha256, file_sha256, evidence;
};

ray_query_input load_ray_queries(const std::filesystem::path &path) {
  constexpr std::size_t count = 4096;
  if (std::filesystem::file_size(path) != count * 28)
    throw std::runtime_error("raw ray sidecar has the wrong byte length");
  std::vector<std::uint8_t> bytes(count * 28);
  std::ifstream input(path, std::ios::binary);
  input.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  if (!input || input.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("cannot read exact raw ray sidecar");
  ray_query_input result;
  result.rays.resize(count);
  std::size_t offset = 0;
  for (auto &ray : result.rays) {
    for (float &value : ray) {
      std::uint32_t bits = 0;
      for (unsigned shift = 0; shift < 32; shift += 8)
        bits |= std::uint32_t(bytes[offset++]) << shift;
      value = std::bit_cast<float>(bits);
      if (!std::isfinite(value))
        throw std::runtime_error("raw ray sidecar contains a non-finite value");
    }
    const float length2 = ray[3]*ray[3] + ray[4]*ray[4] + ray[5]*ray[5];
    if (ray[6] <= 0 || std::abs(length2 - 1.0f) >
        8.0f * std::numeric_limits<float>::epsilon())
      throw std::runtime_error("raw ray sidecar contains an invalid ray");
  }
  result.file_sha256 = sha256_hex(bytes);
  const std::string_view tag = "bc-ray-grid-v1";
  std::vector<std::uint8_t> identity(tag.begin(), tag.end());
  identity.push_back(0);
  append_u32_le(identity, count);
  identity.insert(identity.end(), bytes.begin(), bytes.end());
  result.sha256 = sha256_hex(identity);
  return result;
}

Manifold import_exact_ray_source(const MeshGL &raw) {
  // Doubles preserve every supplied f32 coordinate, including during export
  // auditing. Reject native simplification, welding, retriangulation or repair.
  manifold::MeshGL64 imported;
  imported.numProp = 3;
  imported.vertProperties.assign(raw.vertProperties.begin(), raw.vertProperties.end());
  imported.triVerts.assign(raw.triVerts.begin(), raw.triVerts.end());
  imported.faceID.resize(raw.NumTri());
  for (std::size_t i = 0; i < raw.NumTri(); ++i) imported.faceID[i] = i;
  Manifold source(imported);
  const auto reject = [] {
    throw std::runtime_error("not-equivalent: Manifold import changed exact source geometry or topology");
  };
  if (source.Status() != Manifold::Error::NoError) reject();
  const auto exported = source.GetMeshGL64();
  if (exported.numProp != 3 || exported.NumVert() != raw.NumVert() ||
      exported.NumTri() != raw.NumTri() || exported.faceID.size() != raw.NumTri() ||
      !exported.mergeFromVert.empty() || !exported.mergeToVert.empty() ||
      std::size_t(source.NumVert()) != raw.NumVert()) reject();
  using point_bits = std::array<std::uint64_t, 3>;
  std::map<point_bits, std::uint32_t> source_ids;
  const auto key = [](const auto &mesh, std::size_t i) {
    point_bits result{};
    for (std::size_t a = 0; a < 3; ++a) {
      const double value = mesh.vertProperties[i * 3 + a];
      if (!std::isfinite(value))
        throw std::runtime_error("not-equivalent: non-finite source coordinate");
      result[a] = std::bit_cast<std::uint64_t>(value);
    }
    return result;
  };
  for (std::size_t i = 0; i < raw.NumVert(); ++i)
    if (!source_ids.emplace(key(raw, i), std::uint32_t(i)).second) reject();
  std::vector<std::uint32_t> ids(raw.NumVert());
  std::vector<bool> seen_vertices(raw.NumVert()), seen_faces(raw.NumTri());
  for (std::size_t i = 0; i < exported.NumVert(); ++i) {
    const auto found = source_ids.find(key(exported, i));
    if (found == source_ids.end() || seen_vertices[found->second]) reject();
    ids[i] = found->second;
    seen_vertices[ids[i]] = true;
  }
  for (std::size_t i = 0; i < exported.NumTri(); ++i) {
    const auto face = exported.faceID[i];
    if (face >= raw.NumTri() || seen_faces[face]) reject();
    seen_faces[face] = true;
    const auto corners = exported.GetTriVerts(i);
    for (std::size_t a = 0; a < 3; ++a)
      if (corners[a] >= ids.size()) reject();
    bool matches = false;
    for (std::size_t shift = 0; shift < 3; ++shift)
      matches |= ids[corners[0]] == raw.triVerts[face*3 + shift] &&
                 ids[corners[1]] == raw.triVerts[face*3 + (shift+1)%3] &&
                 ids[corners[2]] == raw.triVerts[face*3 + (shift+2)%3];
    if (!matches) reject();
  }
  return source;
}

std::vector<ray_hit_output> run_ray_batch(const Manifold &source,
                                         const ray_query_input &queries) {
  // Output allocation, segment conversion, native all-hit allocation and sort,
  // first selection, f32 conversion, writes and all-hit destruction are timed.
  std::vector<ray_hit_output> output(queries.rays.size());
  oneapi::tbb::parallel_for(std::size_t{0}, queries.rays.size(), [&](std::size_t i) {
    const auto &ray = queries.rays[i];
    const manifold::vec3 origin{ray[0], ray[1], ray[2]};
    const manifold::vec3 direction{ray[3], ray[4], ray[5]};
    const auto hits = source.RayCast(origin, origin + direction * double(ray[6]));
    if (hits.empty()) return;
    const auto &hit = hits.front();
    output[i] = {true, {float(hit.distance * double(ray[6])),
                       float(hit.position.x), float(hit.position.y), float(hit.position.z)}};
  });
  return output;
}

std::vector<std::uint8_t> ray_semantic_bytes(const std::vector<ray_hit_output> &hits) {
  std::vector<std::uint8_t> bytes;
  append_u64_le(bytes, hits.size());
  for (const auto &hit : hits) {
    append_u32_le(bytes, hit.hit ? 1 : 0);
    for (float value : hit.values) append_float_le(bytes, hit.hit ? value : 0.0f);
  }
  return bytes;
}

certified_output certify_ray_batch(const std::vector<ray_hit_output> &hits) {
  certified_output result;
  result.passed = hits.size() == 4096;
  fnv1a64 canonical;
  for (const auto &hit : hits) {
    // Hit flags are u32, unlike the common helper's u64 counter method.
    for (unsigned b = 0; b < 4; ++b) canonical.byte(b == 0 && hit.hit ? 1 : 0);
    if (!hit.hit) continue;
    if (hit.values[0] < 0 || !std::all_of(hit.values.begin(), hit.values.end(),
        [](float v) { return std::isfinite(v); })) {
      result.passed = false;
      ++result.invalid_values;
      continue;
    }
    for (float v : hit.values) canonical.i64(quantize(v));
  }
  result.canonical_digest = canonical.hex();
  fnv1a64 exact;
  for (const auto byte : ray_semantic_bytes(hits)) exact.byte(byte);
  result.exact_digest = exact.hex();
  result.canonicalization = "ray order; u32 hit flag; hit distance and native xyz quantized to 1e-6";
  if (!result.passed) result.failure = "invalid native ray batch output";
  return result;
}
