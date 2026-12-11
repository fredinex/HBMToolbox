- **`Tools.blockmesh`: bridges between two surfaces, shell walls, and joining onto parts of the
  deck.** `bridge` fills the space between two patches of the same layout with hexahedra and
  pentahedra, whatever their size, shape and numbering; `SolidMesh.patch` takes the patches off
  a body. `extrude_line` sweeps a line into shells and `add_shells` writes them. `onto=` on
  `add_mesh` and `add_shells` uses the nodes of existing parts where the mesh stands on them,
  and refuses a mesh that only touches. Until now a spoke or a tube in a bore had to be numbered
  by hand. Checked on a steering wheel: three spokes between hub and rim, a shell column
  sharing 100 nodes with the hub, one connected piece, smallest scaled Jacobian 0.60.
