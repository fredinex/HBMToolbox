- **MCP: a model from nothing.** `new_deck(title, units)` starts an empty working copy; the
  recipes `add_elastic_material`, `mesh_extrusion` and `fill_with_tets` build in it.
- **MCP: the server's instructions fit what clients keep.** They had grown to 4306 characters
  and Claude Code cuts at 4096, so the last recipes were missing. The list now gives required
  parameters and a short phrase; a test keeps the whole below 4000.
- MCP: `status` says the viewer shows the working copy when it holds it (it said "no deck"), and
  `show` on a deck without elements says that there is nothing to draw.
