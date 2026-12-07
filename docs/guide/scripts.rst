Command-line scripts
====================

``scripts/`` holds thin command-line front-ends over the library: they parse
arguments and orchestrate, while the work lives in
:doc:`Tools <tools>` and :doc:`InjuryExtractor <injury>`. Each takes ``--help``.

Model editing
-------------

``smoothMesh.py``
    Taubin-smooth shell and solid parts
    (:class:`~HBMToolbox.Tools.smoother.MeshSmoother`)::

        smoothMesh.py model.k -p 10,11,12 -i 30 -o out.k

    ``-p`` takes a comma- and/or space-separated part list. ``-a`` turns on
    feature preservation (off by default for shells; see :doc:`tools`).
    ``--spikes 0.1`` first puts back nodes pushed out of the surface,
    ``--tangential N`` lastly evens out distorted elements without changing the
    shape, ``--length L`` sets what the Taubin passes remove.
    ``--calibrate`` tries plans and uses the best, ``--reference REF`` makes the
    closest to a reference mesh win. ``--onlySmoothed`` writes only the smoothed
    parts::

        smoothMesh.py model.k -p 10 -a 45 --calibrate -o out.k

``interpolateByKriging.py``
    Morph parts onto a target posture by dual kriging -- a CLI over
    :func:`~HBMToolbox.Tools.morph.morph_to_target`::

        interpolateByKriging.py -m model.k -p 5 -t target.k -o morphed.k

    Each ``-p`` is one kriging group. ``-c`` adds explicit control-point nodes,
    ``--useTiedContacts`` derives them from ``*CONTACT_TIED_*``,
    ``--enforceContacts`` keeps the morph out of penetration, and
    ``--distance edge_graph`` makes the kernel follow the mesh rather than a
    straight line.

``scaleShellThickness.py``
    Scale the nodal thickness of shell parts::

        scaleShellThickness.py -i model.k -s 1,1.2 -s 5,0.8 -o scaled.k

    Parts whose shells carry no nodal thickness are converted from their
    ``*SECTION_SHELL``. The output is a reduced, runnable sub-deck of the scaled
    parts; to scale them inside the whole model, call
    :func:`~HBMToolbox.Tools.thickness.scale_shell_thickness` on it.

``convertUnits.py``
    Convert a model between unit systems
    (:func:`~HBMToolbox.Tools.units.convert_deck`)::

        convertUnits.py -m model.k --from kg-mm-ms --to t-mm-s -o converted/

    Reads a single file or an ``*INCLUDE`` structure and writes it back the way
    it came -- one file per include under ``-o`` (``--flat`` inlines them
    instead). ``--dry-run`` reports without writing, ``--list`` names every
    value that was left alone, and ``--strict`` exits non-zero if anything was.

``positionModel.py``
    Re-pose a model by articulating its PRIMER tree until nominated reference
    nodes reach target coordinates
    (:class:`~HBMToolbox.Tools.positioning.solve.TreePositioner`)::

        positionModel.py -m model.k -t posture.k -n 10597,20589 -o posed.k
        positionModel.py -m model.k -r 10597,-12.0,3.5,940.0 -o posed.k

    The targets come from a posed copy of the same model (``-t`` with ``-n``,
    matched by node id) or one at a time on the command line (``-r NODE,X,Y,Z``).
    ``--lock-root`` keeps the dummy where it is and articulates only,
    ``--limits`` chooses which stop angles bound the joints, ``--no-blend`` moves
    only the nodes the assemblies carry (which tears the mesh at every hinge --
    useful to see the articulation on its own), and ``--check-quality`` runs the
    element check on the result. Exits non-zero when a reference node did not
    reach its target, so it gates a pipeline; ``--strict`` also fails when
    something was left out of the move. See :doc:`tools`.

``projectNodes2Shells.py``
    Project nodes onto a shell surface
    (:class:`~HBMToolbox.Tools.projection.Node2ShellProjector`).

``extractPartsFromModel.py``
    Write a self-contained sub-deck of the selected parts
    (:meth:`~HBMToolbox.DynaParser.model.deck.Deck.reduce`).

Checking
--------

``checkMesh.py``
    Element quality (:class:`~HBMToolbox.Tools.quality.MeshQuality`), and with
    ``-P`` also the initial contact penetration
    (:class:`~HBMToolbox.Tools.penetration.PenetrationChecker`, opt-in)::

        checkMesh.py -i morphed.k -p 5,7 --minJacobian 0.3

    Exits non-zero when anything is flagged, so it works as a pipeline gate.
    ``-o`` writes the flagged elements out as ``*SET_SHELL`` / ``*SET_SOLID`` for
    review. See :doc:`checks`.

Inspecting
----------

``readWriteDeck.py``
    Read a deck and write it back -- the round-trip / canonical-order check.

``build_deck.py``
    The other direction: build a small but complete deck **from scratch** in
    memory -- title, material, a unit cube of nodes, a solid part and a shell
    part -- and write it out. It is the worked example of the convenience API
    (``deck.set_title`` / ``add_material_elastic`` / ``add_solid_section`` /
    ``add_part`` / ``add_nodes`` / ``add_element_solid``, each returning the
    keyword it created so the rest is set as attributes)::

        build_deck.py -o cube.k
        build_deck.py            # print the deck to stdout

``compareModels.py``
    Diff two decks on the **value** level -- a CLI over
    :class:`~HBMToolbox.Tools.change.ChangeCheck`, the same report an agent's
    ``check`` reads. Fields are compared one by one, reals within ``--rel`` of
    their size (and ``--tol`` absolutely), so a reformatted value is not a
    difference. Reported per keyword family (``node (762997): 50 changed``,
    ``*MAT_ELASTIC``, ...) with its size in the decks, the families sorted under
    their topic (mesh; parts, sections, materials; sets; contacts; ...; control
    and output), then per part, then the comparison's notes (a keyword defined
    twice, a repeated id); each section under its heading. ``--only``
    restricts to ``mesh`` (nodes + elements), ``materials`` (materials + curves),
    ``parts`` (parts + section / hourglass / material), ``contacts`` (contacts +
    sets) or a single kind::

        compareModels.py OLD.k NEW.k --only parts
        compareModels.py OLD.k NEW.k --only mesh --tol 1e-4

    Each family also says where its differences live: every entity, the
    **include file** of each deck holding them (where a deck has more than one
    file), and a ``detail`` block that
    spells a few out -- the changed fields as ``old -> new``, the part or title,
    and the position in each deck as ``file:line``, echoing the source line
    (nodes, elements, parameters) or the differing card lines (parts, materials,
    sections, ...). ``--detail N`` sets how many (``0`` disables), ``-v`` spells
    out every one, ``--full`` lifts the caps, ``--summary`` prints families and
    parts only, ``--no-locate`` skips the ``file:line`` scan on a very large
    model, and ``--audit`` adds the verdict (the audits the change calls for)::

        compareModels.py OLD.k NEW.k --only nodes --detail 10

    Exit non-zero on any difference.

``readBinout.py`` / ``readD3Plot.py``
    List and dump the branches, channels and states of a result file.

Injury
------

``extractInjuries.py``
    Compute the criteria from a ``binout`` and report them (HIC, BrIC, CSDM, MPS,
    PVP, rib fracture, section forces, Tibia Index).

``evalValidationCase.py``
    Evaluate runs of a validation load case of the OpenVT / HBM4VT catalogue
    (:doc:`validation`): the checks, the deflection levels, the rib-fracture risks
    and the case's score per setup; ``--out DIR`` writes ``report.json`` and the
    figures; ``--reference`` compares every signal and risk with Dynasaur's
    output CSV of the same run::

        evalValidationCase.py bouquet_1994 Loadcases/bouquet_1994-main \
            --setup Sternum_LS --binout runs/sternum_ls --reference

Export and visualisation
------------------------

``export2Surface.py``
    Extract the model surface as STL / OBJ / keyword file.

``export2USD.py``
    Export to OpenUSD -- optionally animated from ``d3plot`` states and coloured
    by a nodal result (e.g. maximum principal strain).

``export2Blender.py`` / ``import_to_blender.py``
    Export a scene for Blender, one collection per part.

Running from a shared checkout
------------------------------

The scripts can be run straight from one central checkout, with users pointing
``PYTHONPATH`` at it::

    export PYTHONPATH=/opt/pyHBMToolbox
    python /opt/pyHBMToolbox/scripts/readWriteDeck.py -m model.k

One thing to settle before handing that out: CPython writes a ``__pycache__``
directory next to every module it imports, so the first user to run a script
leaves cache directories owned by their account all over the library, and
everyone after them hits permission errors on those directories or silently
recompiles on every run.

Byte-compiling the tree at deploy time avoids it, because an import that finds
an up-to-date ``.pyc`` writes nothing. ``./build.sh --release`` does this on
every build; when deploying for other users, add ``--readonly``, which also
drops write permission so a stray import cannot create a cache directory at all
(CPython silently ignores a ``.pyc`` it cannot write, so users see no error).
Both cover ``HBMToolbox/``, ``scripts/`` and ``scripts-mcp/`` (the MCP server
imports its modules from its own directory). Compile with the interpreter the
users run -- ``PYTHON=/path/to/python ./build.sh ...`` -- since a ``.pyc`` is
kept per Python version::

    ./build.sh --release --readonly

Re-run that after **every** update of the deployed checkout: ``--readonly``
compiles with ``unchecked-hash`` invalidation, so Python trusts the cached
bytecode without reading the sources and will not notice changed ``.py`` files
on its own. (Plain ``--release`` uses ``checked-hash``, which does notice edits,
which is why it is safe to leave in a development checkout.) The frozen tree is
read-only for its owner too, so editing, ``git pull`` and further builds need
the permission back -- ``./build.sh --clear`` restores it as part of cleaning,
or undo it by hand with ``chmod -R u+w HBMToolbox scripts scripts-mcp``.

If freezing the tree is not an option, users can redirect their caches instead
by setting ``PYTHONPYCACHEPREFIX`` to a directory they own, and Python mirrors
the whole ``__pycache__`` tree there::

    export PYTHONPYCACHEPREFIX="$HOME/.cache/pyhbmtoolbox-pyc"

``PYTHONDONTWRITEBYTECODE=1`` also works, at the cost of recompiling every
module on every run. Where it is possible at all, installing the wheel into a
per-user virtualenv (``./build.sh --install``) is better than sharing a
checkout: pip byte-compiles at install time into a directory the user owns.
