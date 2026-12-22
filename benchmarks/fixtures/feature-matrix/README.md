# Feature-matrix query fixtures

These four files are the exact shared query inputs for the cross-library
feature matrix. Each contains 4,096 ordered `xyz` records as raw little-endian
`f32` values (49,152 bytes). They are generated once by BoolCompute's
integer-only `bc-query-grid-v1` schedule and are read unchanged by every
competitor adapter.

| Scale | Tagged query SHA-256 | Raw file SHA-256 |
|---|---|---|
| Small | `46ae14f52c0c96eec62695271af56cfdd710fc8c465d4dda79a768d2094ba068` | `4d3e698b3c8dc447929b5c78e0c012e2102edc3a4a715e84417d1a4670601187` |
| Medium | `3d4977d137ba4fd4c5cbb976c8a73d2d67b085dce54885886b781425b768b6f9` | `357f50e20ceb787b7e3c50308423db934ad02517d2e631e1c45cde233fb97dea` |
| Huge | `ce4446357ce7c8fa5189c1c408d612f5542b5df7ac69f097aa9a62b60f0494bc` | `e192fb16c0fd65bf11a1aa26c0f3402f838cb01fab5b2d12d320bbb0a83c6853` |
| Giant | `1ca398507d05f4d99274da151cea3f773185000e0c6e54129ec00ab1e6dcc806` | `2ec5a3903c21d7ba9d3c5c8a703f1f49836eae51c559d166a64822f2fd960cd1` |

The tagged digest is
`SHA256("bc-query-grid-v1\0" || u32le(4096) || raw_file_bytes)` and is the
query identity used by the workload manifest. The raw-file digest is included
only for ordinary artifact verification.

The four `*-rays.f32le` files are the exact shared first-hit ray workloads.
Each contains 4,096 ordered records of origin `xyz`, normalized direction
`xyz`, and maximum distance as seven raw little-endian `f32` values (114,688
bytes). Every fourth ray is a deliberate outward miss; the remaining rays
cross the fixture interior. The tagged digest is
`SHA256("bc-ray-grid-v1\0" || u32le(4096) || raw_file_bytes)`.

| Scale | Tagged ray SHA-256 | Raw file SHA-256 |
|---|---|---|
| Small | `da4bf19eaf52597996def04e4e0752118205d9d972a9c72bbe38a438c9310aba` | `8ef8d3d3c0624a5d4d38493e2da619127389ddff721152b141d4b3275fe5d9cc` |
| Medium | `4c26646062ae02014fa45962c0658967378b9507a6495d73ebdf92094329b25c` | `af655c33ad6fc1f51fbb7f22e674099b79bd1e5bcd40f01aa11c6b587a22223e` |
| Huge | `582abf5683044143237a17cfb4d12a50fd5ae737461c7faf01e7f69e81325243` | `41188acfdd6d073fd585263c96a4cf52d55d2769d9eb77fef63e9da2123da703` |
| Giant | `cef522078d04d8504ad2470d831342f54b74babebe8d41c5746e81704a85e3ed` | `e0b002ddb04fb099589cd2905dda5713bfe513d2f375e8b147743058b98e2960` |
