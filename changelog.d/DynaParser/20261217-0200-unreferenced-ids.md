- **`ids.unreferenced`: what is defined and named by nothing.** One walk over the
  id-reference declarations lists, per kind, the ids the keywords define that no other
  keyword refers to -- a material no part takes, a leftover section, a curve nothing
  reads, a set nothing uses, a part without elements. Ranges of a generated set count
  as references; `&parameter` ids, undeclared keywords and blocks kept unread
  (`unread=deck.unsupported_names`) are listed in `skipped`, so `complete` says whether
  the list is a proof. Nodes, elements, contacts, joints and sensors are left out by
  default (`UNUSED_KINDS`). Under a tenth of a second on a whole body model.
