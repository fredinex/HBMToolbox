- **GlView: the camera zooms and spins about its pivot, and `Camera.on_axis`
  gives the middle of the view at a point's depth.** With a pivot chosen,
  `Camera.zoom` slides the view so the pivot stays where it is on the screen
  (before, the wheel always zoomed about the middle), and `Camera.spin`
  measures the hand's angle about the pivot's place on the screen rather
  than the middle of the viewport. `Camera.on_axis(point)` is where the line
  of sight through the focal point crosses the depth of `point`: the focal
  point's own depth drifts with every turn about a point away from the
  middle, so a pivot "in the middle" taken there can lie far in front of or
  behind the model. `Gestures.wheel` takes the pointer position (`at=`) for a
  caller that chooses a pivot under it. Tested: the pivot stays on screen
  through zooms in and out, a quarter turn swept round the pivot is a quarter
  turn, `on_axis` lands in the middle at the point's depth.
