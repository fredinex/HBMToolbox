- **`Results.messages`: a message keeps the nodes, elements and parts its
  texts name.** `Message.mentions` holds `(kind, id)` -- `node`, `part`,
  `element` or `element:shell` / `solid` / `beam` / `tshell` where the text
  says which -- from every time the message was written, not only the three
  example texts (up to `MAX_MENTIONS`). `mentions(text)` reads one text; a
  node set and "number of nodes 364" are not read as nodes.
