"""Deform the model to a target deck, kriging chosen parts to follow their interface.

Parameters
----------
target : str
    Path of the target deck: a deformed variant of the same model (same node
    ids); only its nodal coordinates are used.
parts : list of int, or list of lists of int
    The parts to krige. A flat list is one group kriged together; a list of
    lists is several groups, kriged in turn.
use_tied : bool
    Also anchor the morph on the parts' ``*CONTACT_TIED_*`` partners.
enforce_contacts : bool
    Keep the kriged parts out of their sliding-contact partners (slower).
contact_thickness : bool
    With ``enforce_contacts``, also keep the contact thickness (the shell
    thicknesses, SAST/SBST/SFSAT/SFSBT of the card) as the penetration check
    measures it (default on; off rests the nodes on the mid-surfaces).
obstacles : list of lists of int
    Part groups the kriged parts must stay out of, corrected after the morph.
clearance : float
    Gap to keep from the obstacles, in model length units.
attachment_transition : float
    Length over which the clearance ramps up from the parts' attachment, so an
    insertion stays on its bone.

Every node the target defines outside the kriged parts takes the target's
coordinates; the kriged parts' interface lands exactly on the target and
their interior follows smoothly. With enforce_contacts the contacts round the
kriged parts are measured before and after (PenetrationChecker). Fails, and
makes no version, when a clearance pass does not converge, or when the kriged
parts penetrate a contact, or cross an edge, as they did not before.
"""

from pathlib import Path


def run(deck, *, target, parts, use_tied=False, enforce_contacts=False, contact_thickness=True,
        obstacles=(), clearance=0.0, attachment_transition=0.0):
    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import morph_to_target

    path = Path(target).expanduser()
    if not path.is_file():
        raise SystemExit(f"no target deck at {path} -- the run fails and makes no version")
    try:
        report = morph_to_target(deck, read(path), parts, use_tied=bool(use_tied),
                                 enforce_contacts=bool(enforce_contacts),
                                 contact_thickness=bool(contact_thickness),
                                 obstacles=[list(g) for g in obstacles] or None,
                                 clearance=float(clearance),
                                 attachment_transition=float(attachment_transition))
    except ValueError as exc:
        raise SystemExit(f"{exc} -- the run fails and makes no version") from None
    print(report.text())
    if not report.contacts_ok:
        raise SystemExit("the kriged parts penetrate a contact as they did not before "
                         "(see above) -- the run fails and makes no version")
    if not report.ok:
        raise SystemExit("the clearance pass did not succeed -- the run fails and makes "
                         "no version")
