- **`read_messages` names the nodes of out-of-range forces and velocities, and
  `discover` finds a compressed `cpr_d3plot` family.** The message reader takes
  the node list after `*** termination due to out-of-range forces` (or
  velocities) as `RunMessages.out_of_range`: ids alone, several to a line, an
  id with its values after it, or `node 123`; the lists of every `mes` file
  together. A stated node count the ids do not reach is listed as
  unrecognised, and a mere mention (the input echo) is not a finding. The
  exact layout was not at hand -- only descriptions of it -- so the reader is
  tolerant and says when it falls short. `SolverHealth(messages=...)` flags it
  as `out_of_range`. `discover` takes `cpr_d3plot`, `cpr_d3plot01` ... as the
  run's d3plot family where there is no `d3plot`.
