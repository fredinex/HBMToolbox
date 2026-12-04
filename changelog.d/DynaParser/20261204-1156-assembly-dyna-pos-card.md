- **`*ASSEMBLY` always writes the positioning-cable node card when `dyna_pos` is
  non-zero.** PRIMER reads that card whenever the flag is set (users manual,
  `*ASSEMBLY`), so leaving it out for an empty node list made PRIMER take the
  next line as the card. An empty list is now written as `0`, and a `0` read back
  means "no node": the list round-trips empty and is never renumbered.
