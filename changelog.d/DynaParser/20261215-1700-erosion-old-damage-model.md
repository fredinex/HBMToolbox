- **`*MAT_ADD_EROSION` reads the damage model of R10 and before.** R11 moved
  GISSMO and DIEM to `*MAT_ADD_DAMAGE_GISSMO` / `_DIEM` and left only IDAM and
  LCREGD on card 3, but LS-DYNA still reads the old form ("still available for
  backward compatibility"). Following the R9 manual, card 3 now carries
  `DMGTYP`, `LCSDG`, `ECRIT`, `DMGEXP`, `DCRIT`, `FADEXP`; `IDAM > 0` reads the
  GISSMO card `SIZFLG`, `REFSZ`, `NAHSV`, `LCSRS`, `SHRF`, `BIAXF`, and
  `IDAM < 0` reads |IDAM| DIEM card pairs (`dityp_k`, `p1_k`, `p2_k`, `p3_k`;
  `detyp_k`, `dctyp_k`, `q1_k`, `q2_k`), all before cards 4 and 5, which used
  to swallow them. They are written only when the deck has them; a card 3 held
  for its place is written as before (IDAM and LCREGD zero). Curve references
  (LCSDG, LCSRS, negative ECRIT / FADEXP, P1, negative Q1 for DETYP = 0) and
  unit dimensions (REFSZ a length, Q1 a length or, for DETYP = 1, an energy
  per area) are declared. `*MAT_ADD_DAMAGE_GISSMO` already had all cards of the
  draft manual.
