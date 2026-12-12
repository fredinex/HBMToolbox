"""Mesh a solid part anew, in place: in tetrahedra or in hexahedra (pentahedra where needed).

Parameters
----------
part : int
    The solid part. It keeps its id, material and title; its old elements go.
size : float
    Edge length of the new elements, e.g. 5.
elements : str
    "tetra" or "hexa".
surface : str or None
    "keep" (tetra only: the surface nodes stay, so shells on it, neighbours sharing its
    nodes and node sets there keep them) or "remesh"; null: keep for tetra, remesh for hexa.
neighbours : str
    With a new surface, other elements that use the part's nodes (a neighbour's solids,
    membranes only partly on it): "refuse" -- reported, nothing changes -- or "tie": they
    keep the old nodes, tied to the new outer faces by *CONTACT_TIED_..._TO_SURFACE_OFFSET.
    Ask the user before "tie": it puts contacts into the model.
shells : str
    "rebuild": shell parts lying wholly on the surface (a coat, a capsule) are made anew on
    the new surface; "keep": they stay (tied, with neighbours "tie").
accept_quality : bool
    Take a sound mesh that misses the quality asked for -- only when the user says so.
force : bool
    Leave sets or outputs that name removed nodes or elements dangling -- only when the user
    says so; check then names them.
ids_from : int or None
    Where the new node and element ids begin, e.g. 12000000: the lowest free ids from there
    on (ids in use are stepped over), the remade coat shells' too. Null: the usual new ids.
dry_run : bool
    Only mesh and report what would happen; no version.

Where the part's section has a formulation for the other element shape, the part gets a
copy of it with one that fits (13 for tets, 1 for hexahedra). Fails, and makes no version,
when the part's surface is no closed body, a neighbour or a set blocks, or the mesh misses
its checks; the message says which.
"""


def run(deck, *, part, size, elements="tetra", surface=None, neighbours="refuse",
        shells="rebuild", accept_quality=False, force=False, ids_from=None, dry_run=False):
    from HBMToolbox.Tools.repart import compute_remesh

    try:
        plan = compute_remesh(deck, int(part), float(size), elements=elements,
                              surface=surface, neighbours=neighbours, shells=shells)
        print(plan.text())
        if dry_run:
            print("dry run: nothing changed")
            return
        report = plan.apply(deck, accept_quality=bool(accept_quality), force=bool(force),
                            ids_from=ids_from)
    except ValueError as exc:
        raise SystemExit(f"{exc}\n-- the run fails and makes no version") from None
    print(report.text())
