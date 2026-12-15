- **`*PART_FIELD`: a part heading is not taken for the `NHV` card.** The count card
  is recognised by a blank column 1 and a count in column 2; a following part's
  heading that starts with ten blanks and a number (`          2         left femur`)
  passed for it and swallowed the part. Now nothing may follow column 2 on the
  card (fixed width; a free-format card is read as before). Found in a review of
  the draft-manual cards; tested in `tests/test_manual_mat_section_part.py`.
