- **Surface smoothing and the mesh quality check are faster**, with the same results. On a
  full human body model (1.9 million elements), `MeshQuality.run` takes 3.2 s instead of
  6.0 s. `smooth_surface` on its three largest solid parts takes 6.6 s instead of 15.9 s;
  that time includes the quality check it runs. `MeshQuality` measures all blocks of
  an element kind together and still reports the findings block by block. The smoother
  builds its surface topology and orientation from arrays, not face by face.
  `SurfaceLocator.nearest` (`Tools.closest_point`) handles all points at once and is
  about 20 times faster for points near the surface. Of equally near triangles, it now
  always returns the lowest index.
