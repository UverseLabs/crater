/* The header is also plain C. */
#include "crater.h"

#include <stdio.h>

int main(void) {
  CraterMesh *ball = NULL;
  CraterMesh *small = NULL;
  CraterSimplifySettings settings = CRATER_SIMPLIFY_SETTINGS_INIT;
  CraterMeshArrays arrays;
  settings.set = CRATER_SIMPLIFY_TRIANGLES;
  settings.triangles = 100;
  if (crater_sphere(1, 32, 16, &ball) || crater_simplify(ball, &settings, &small) ||
      crater_mesh_arrays(small, &arrays)) {
    printf("%s\n", crater_last_error());
    return 1;
  }
  printf("%d triangles\n", (int)arrays.triangle_count);
  crater_mesh_free(small);
  crater_mesh_free(ball);
  return 0;
}
