"""Shapes for the tests, and ways to compare results."""

import numpy as np

import crater


def grid(rows: int, columns: int) -> np.ndarray:
    """Triangles of a grid that closes in both directions."""
    a = np.arange(rows * columns).reshape(rows, columns)
    b, c = np.roll(a, -1, 0), np.roll(a, -1, 1)
    d = np.roll(b, -1, 1)
    return np.stack([a, b, c, c, b, d], -1).reshape(-1, 3)


def torus(
    rows: int = 48, columns: int = 24, radius: float = 1.0, tube: float = 0.4, **channels
) -> crater.Mesh:
    u = np.arange(rows) * 2 * np.pi / rows
    v = np.arange(columns) * 2 * np.pi / columns
    u, v = np.meshgrid(u, v, indexing="ij")
    normals = np.stack([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)], -1).reshape(-1, 3)
    middle = np.stack([np.cos(u), np.sin(u), 0 * u], -1).reshape(-1, 3) * radius
    return crater.Mesh(middle + normals * tube, grid(rows, columns), **channels)


def dressed_torus(rows: int = 48, columns: int = 24, material: int = 0) -> crater.Mesh:
    """With everything that a mesh can carry."""
    bare = torus(rows, columns)
    n = bare.vertex_count
    u, v = np.divmod(np.arange(n), columns)
    a, b = u * 2 * np.pi / rows, v * 2 * np.pi / columns
    normals = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1)
    tangents = np.stack([-np.sin(a), np.cos(a), 0 * a, 0 * a + 1], -1)
    colors = np.stack([u / rows, v / columns, 0 * u + 0.5, 0 * u + 1], -1)
    return crater.Mesh(
        bare.positions,
        bare.indices,
        normals=normals,
        tangents=tangents,
        uvs=np.stack([u / rows, v / columns], -1),
        colors=colors,
        materials=np.arange(bare.triangle_count) % 3 + material,
    )


def box(size: float = 1.0) -> crater.Mesh:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size / 2
    sides = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]  # fmt: skip
    return crater.Mesh(corners, sides)


def ball(steps: int = 4, radius: float = 1.0) -> crater.Mesh:
    """A box with rounder and rounder sides."""
    points, sides = box().positions.astype(float), box().indices
    for _ in range(steps):
        edges = np.sort(np.concatenate([sides[:, [0, 1]], sides[:, [1, 2]], sides[:, [2, 0]]]), 1)
        edges, own = np.unique(edges, axis=0, return_inverse=True)
        ab, bc, ca = own.reshape(3, -1) + len(points)
        points = np.concatenate([points, points[edges].mean(1)])
        a, b, c = sides.T
        sides = np.concatenate(
            [np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        )
    return crater.Mesh(points / np.linalg.norm(points, axis=1, keepdims=True) * radius, sides)


def without(mesh: crater.Mesh, triangles) -> crater.Mesh:
    return crater.Mesh(mesh.positions, np.delete(mesh.indices, triangles, 0))


def moved(x: float = 0, y: float = 0, z: float = 0, scale: float = 1) -> np.ndarray:
    matrix = np.diag([scale, scale, scale, 1.0])
    matrix[:3, 3] = x, y, z
    return matrix


CHANNELS = ("positions", "normals", "uvs", "colors", "tangents")


def soup(mesh: crater.Mesh) -> np.ndarray:
    """Everything about every corner, in an order that does not depend on the
    order of vertices or triangles."""
    if not mesh.triangle_count:
        return np.empty((0, 0))
    parts = [getattr(mesh, name) for name in CHANNELS]
    rows = np.concatenate([part[mesh.indices] for part in parts if part is not None], 2)
    rows = rows.astype(np.float64) + 0.0
    rows = rows.reshape(len(rows), -1)
    # Each triangle starts with its smallest corner.
    corners = rows.reshape(len(rows), 3, -1)
    first = np.lexsort(corners[:, :, :3].transpose(2, 0, 1)[::-1], axis=1)[:, 0]
    corners = np.stack([np.roll(t, -k, 0) for t, k in zip(corners, first, strict=True)])
    rows = corners.reshape(len(rows), -1)
    if mesh.materials is not None:
        rows = np.concatenate([rows, mesh.materials[:, None]], 1)
    return rows[np.lexsort(rows.T[::-1])]


def same(a: crater.Mesh, b: crater.Mesh, tolerance: float = 0) -> None:
    for name in (*CHANNELS, "materials"):
        if a.triangle_count or b.triangle_count:
            assert (getattr(a, name) is None) == (getattr(b, name) is None), name
    assert a.triangle_count == b.triangle_count
    if tolerance:
        # Sorting would mix up what is nearly equal. The order is the same anyway.
        for name in CHANNELS:
            left, right = getattr(a, name), getattr(b, name)
            if left is not None:
                np.testing.assert_allclose(
                    left[a.indices], right[b.indices], rtol=0, atol=tolerance, err_msg=name
                )
        if a.materials is not None:
            np.testing.assert_array_equal(a.materials, b.materials)
        return
    left, right = soup(a), soup(b)
    np.testing.assert_allclose(left, right, rtol=0, atol=tolerance)
