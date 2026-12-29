"""Closes the holes of a model and saves it.

python repair_file.py broken.stl fixed.stl
"""

import sys

import crater

if len(sys.argv) != 3:
    sys.exit(__doc__)

mesh = crater.read_mesh(sys.argv[1])
result = crater.repair(mesh)
print(f"{mesh.triangle_count:,} triangles, {result.holes_filled} holes filled")
print("The model is closed." if result.closed else "The model still has open edges.")
crater.write_mesh(result.mesh, sys.argv[2])
