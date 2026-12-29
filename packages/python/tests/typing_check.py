"""For mypy only: what an editor knows about the results."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

import crater

if TYPE_CHECKING:
    from typing import assert_type

    def check(mesh: crater.Mesh, matrix: npt.NDArray[np.float64], gpu: crater.Gpu, keep: bool) -> None:
        assert_type(crater.subtract(mesh, (mesh, matrix)).operands, npt.NDArray[np.uint32])
        assert_type(crater.union(mesh, [mesh, (mesh, matrix)]), crater.BooleanResult)
        assert_type(crater.repair(mesh).mesh, crater.Mesh)
        assert_type(gpu.repair(mesh, keep=True).mesh, crater.GpuMesh)
        assert_type(gpu.subtract(mesh, mesh), crater.BooleanResult)
        assert_type(gpu.subtract(mesh, mesh, keep=True), crater.GpuMesh)
        assert_type(gpu.smooth(mesh, keep=True).numpy(), crater.Mesh)
        assert_type(gpu.inspect(mesh), crater.MeshReport)
        assert_type(gpu.inspect(mesh, keep=True), crater.GpuResult[crater.MeshReport])
        assert_type(gpu.edges(mesh, keep=True), crater.GpuArray)
        assert_type(gpu.split(mesh, (0, 0, 0), (0, 0, 1), keep=True), crater.SplitResult[crater.GpuMesh])
        assert_type(crater.split(mesh, (0, 0, 0), (0, 0, 1)).front, crater.Mesh | None)
        assert_type(crater.reconstruct(matrix, matrix), crater.Mesh)
        assert_type(crater.reconstruct(matrix, matrix, details=True), crater.ReconstructResult)
        assert_type(gpu.preview("union", mesh, mesh).size.vertices, int)
