- **Fixed: kriging contacts could lose a node's side at a T-junction.** A node held
  with no gap slides from one sheet onto the next. If rounding passed it to the web
  hanging from the junction edge for one pass, it lost the direction it was held off
  along. The next sheet then took its side from a slightly penetrated position, and
  the node ended up below the sheet. This depended on the CPU: it failed on the CI
  runner and passed here. The node now keeps that direction while on a sheet where it
  has no side.
