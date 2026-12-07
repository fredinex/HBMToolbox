- **Change report (and `compareModels.py`): families sorted by topic, clearer
  lines, the comparison's notes.** `ChangeReport.text()` sorts the keyword
  families under their topic (`Tools.change.TOPICS`: mesh; parts, sections,
  materials; sets; contacts; constraints; loads; curves; parameters; control and
  output), each section under its heading with a blank line between.
  - A family line leads with its size, `*SECTION_SHELL (640): 2 changed [t1 x2]`
    (`(1 -> 0)` where it differs), instead of a trailing `(was 640, now 640)`; the
    largest change names id and field only and adds its relative size
    (`81000101.t1: 1 -> 1.2 (+20.0%)`, not for node coordinates).
  - Field names drop their container (`cards.endtim` is `endtim`); long id lists
    wrap at 100 columns; include files are listed only where a deck has several
    (one line when both decks hold them in the same files).
  - Parameters are one family (`parameter`), the rows of a keyed table
    (`*BOUNDARY_SPC_NODE nid=2`) their keyword's, counted by rows.
  - `ChangeReport.notes` carries the comparison's diagnostics (a keyword defined
    twice, a repeated id) within the scope compared; the text ends with them.
  - Checked on a THUMS AM50 V4.1 pair; `summary()` is unchanged, so the
    workspace's version notes are too.
