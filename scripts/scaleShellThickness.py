#!/usr/bin/env python3
"""Scale the nodal thickness of shell parts.

Usage
-----
    # part 1 thicker by 20%, part 5 thinner by 20%
    python scripts/scaleShellThickness.py -i model.k -s 1,1.2 -s 5,0.8 -o scaled.k

Reads the model, reduces it to the listed parts (:meth:`Deck.reduce` -- their
elements and nodes plus the ``*PART`` / ``*SECTION`` / ``*MAT`` / ... cards those
need, so the result is a runnable, self-contained sub-deck), and multiplies the
nodal thicknesses (``THIC1..THIC4``, and ``THIC5..THIC8`` of an eight-node
shell) of every shell by its part's factor -- or, for ``_COMPOSITE`` shells,
every ply's. A zero nodal thickness means the section's and is scaled as that.
The input model is not modified.

Parts whose shells carry no nodal thickness (plain ``*ELEMENT_SHELL``, thickness
coming from ``*SECTION_SHELL``) are converted: the part's section ``T1..T4``,
scaled by the factor, become the elements' nodal thicknesses, and ``_THICKNESS``
is added to the keyword's other options. Per LS-DYNA, a
section whose ``T2..T4`` are blank/zero uses ``T1`` for all four nodes.

The scaling itself is :func:`HBMToolbox.Tools.scale_shell_thickness`, which
also works on a whole model without reducing it first.
"""

import logging
from argparse import ArgumentParser

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import scale_shell_thickness


# ******************************************************************************
def parse_scalings(items) -> dict:
    """``['1,1.2', '5,0.8']`` -> ``{1: 1.2, 5: 0.8}``."""
    scalings = {}
    for item in items:
        pid, _, factor = item.partition(",")
        try:
            scalings[int(pid)] = float(factor)
        except ValueError:
            raise SystemExit(
                f"-s expects <pid>,<factor>, got {item!r}") from None
    return scalings


# ******************************************************************************
if __name__ == "__main__":

    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)

    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", required=True, help="the input model")
    parser.add_argument("-s", "--scale", action="append", default=[], metavar="PID,FACTOR",
                        help="scale part PID's nodal thickness by FACTOR (repeatable)")
    parser.add_argument("-o", "--output", default="scaled.k",
                        help="output file with the scaled parts")
    parser.add_argument("--verbose", action="store_true", help="print debugging output")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    if not args.scale:
        raise SystemExit("give at least one -s <pid>,<factor>")

    scalings = parse_scalings(args.scale)
    deck = read(args.input)

    # a self-contained sub-deck of just those parts (elements + nodes + the cards
    # they need), then scale its thickness in place
    sub = deck.reduce(parts=sorted(scalings))
    report = scale_shell_thickness(sub, scalings)
    for line in report.summary().splitlines():
        logging.info(line)
    if not report.ok:
        raise SystemExit(1)

    n_shells = sum(len(kw.table) for kw in sub.filter("*ELEMENT_SHELL"))
    if not n_shells:
        raise SystemExit("none of the given parts has any shell element")

    sub.write(args.output)
    logging.info("%d shell(s) + %d node(s) written to %s",
                 n_shells, len(sub.get_nodes()), args.output)
