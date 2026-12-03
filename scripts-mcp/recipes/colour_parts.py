"""Give parts a display colour: the PRIMER ``$PR_PART_COL`` code on their ``*PART``.

Parameters
----------
parts : list of int
    Part ids. "The active parts" are the ones shown solid in the live window
    (get_visible_parts); "these" are the ones the user picked (get_selection).
colour : str or list of int
    A name (grey, lightgrey, darkgrey, red, green, blue, yellow, orange, cyan,
    magenta, purple, brown, pink, bone, skin, muscle, tendon, black, white),
    ``"#rrggbb"``, or ``[r, g, b]`` from 0 to 255.
alpha : int
    Opacity from 0 (transparent) to 255 (opaque, the default).

Changes only the colour comment: the solver ignores it, PRIMER, LS-PrePost and
the viewers here show it. PRIMER keeps four bits per channel, so 128 grey is
written as 128 and 200 as 192. Fails (the run makes no version) on an id with
no ``*PART`` or a colour it cannot read.
"""

from HBMToolbox.Tools import colour_parts, primer_color_to_rgb


def run(deck, *, parts, colour, alpha=255):
    if not parts:
        raise SystemExit("no parts given -- nothing to colour")
    try:
        codes = colour_parts(deck, parts, colour, alpha=int(alpha))
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"{exc.args[0]} -- the run fails and makes no version") from None
    code = next(iter(codes.values()))
    print(f"{len(codes)} part(s) coloured {colour!r}: $PR_PART_COL code {code} "
          f"= RGB {primer_color_to_rgb(code)}")
    for pid in codes:
        print(f"  {pid}\t{deck.part(pid).title}")
