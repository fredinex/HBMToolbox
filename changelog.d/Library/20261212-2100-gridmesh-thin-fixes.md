- **Hex mesher: fixes to the refinement of thin parts.** The grid of a third of the size is
  capped at 30 million nodes (it was 100 million, several gigabytes), and the report says when
  thin parts were not looked for. A mesh that falls back to whole cells after folded split
  cells gets its own time for smoothing under `max_seconds`, and no further grid position is
  tried once the time is up. `progress` hears of the search for thin parts and the splitting.
