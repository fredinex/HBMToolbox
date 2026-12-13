- **Swept regions can meet at a cut.** When meshing by regions, swept regions on either
  side of a cut are now swept one after the other. Each one takes the nodes of the cut it
  shares with the one before, with the same core and ring. Before, a cut between two
  swept regions was refused. A long body can now be cut where its cross-section changes.
