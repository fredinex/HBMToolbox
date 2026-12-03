"""Deck methods: adding model items -- parts, sections, materials, curves, constraints,
groups, PRIMER dummies -- and removing parts.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

from ...core.keyword import Keyword


class BuildMixin:
    """Adding model items -- parts, sections, materials, curves, constraints,
    groups, PRIMER dummies -- and removing parts."""

    def add_part(self, id: int, title: str = "", secid: int = 0, mid: int = 0,
                 hgid: int = 0) -> Keyword:
        """Add a ``*PART`` with id ``id`` (and heading ``title``); return it.

        ``secid`` / ``mid`` / ``hgid`` are its section, material and hourglass
        control (a ``&parameter`` reference too); 0, LS-DYNA's "none", leaves
        the field blank. The remaining parameters are set on the returned
        object as attributes, e.g. ``part.eosid = 1`` (and ``part.color`` for
        the LS-PrePost colour).
        """
        from ...keywords.part import PartKeyword

        # every field of the card, blank ones None -- as a part read from a file
        # has them, so part["eosid"] reads None and not a KeyError
        values = PartKeyword.CARDS[0].parse("")
        values["pid"] = id
        for name, value in (("secid", secid), ("mid", mid), ("hgid", hgid)):
            if value is not None and value != 0:
                values[name] = value
        keyword = PartKeyword("*PART", values, title=title)
        self.add(keyword)
        return keyword

    def add_solid_section(self, id: int, title: str | None = None) -> Keyword:
        """Add a ``*SECTION_SOLID`` with id ``id``; return it.

        Passing ``title`` emits the ``_TITLE`` variant. Set the remaining fields
        on the returned object, e.g. ``sec.elform = 1``.
        """
        from ...keywords.section import SectionSolidKeyword

        name = "*SECTION_SOLID_TITLE" if title is not None else "*SECTION_SOLID"
        keyword = SectionSolidKeyword(name, {"secid": id}, title=title)
        self.add(keyword)
        return keyword

    def add_shell_section(self, id: int, title: str | None = None) -> Keyword:
        """Add a ``*SECTION_SHELL`` with id ``id``; return it.

        Passing ``title`` emits the ``_TITLE`` variant. Set the remaining fields
        on the returned object, e.g. ``sec.elform = 2; sec.nip = 5``.
        """
        from ...keywords.section import SectionShellKeyword

        name = "*SECTION_SHELL_TITLE" if title is not None else "*SECTION_SHELL"
        keyword = SectionShellKeyword(name, {"secid": id}, title=title)
        self.add(keyword)
        return keyword

    def add_material_elastic(self, id: int, title: str | None = None) -> Keyword:
        """Add a ``*MAT_ELASTIC`` with id ``id``; return it.

        Passing ``title`` emits the ``_TITLE`` variant. Set the parameters on the
        returned object, e.g. ``mat.ro = 7.85e-9; mat.e = 210000.0; mat.pr = 0.3``.
        """
        from ...keywords.mat import MatElastic

        name = "*MAT_ELASTIC_TITLE" if title is not None else "*MAT_ELASTIC"
        keyword = MatElastic(name, {"mid": id}, title=title)
        self.add(keyword)
        return keyword

    def add_hourglass(self, id: int, title: str | None = None) -> Keyword:
        """Add a ``*HOURGLASS`` with id ``id``; return it.

        Passing ``title`` emits the ``_TITLE`` variant. Set the remaining fields
        on the returned object, e.g. ``hg.ihq = 6; hg.qm = 0.1``.
        """
        from ...keywords.hourglass import HourglassKeyword

        name = "*HOURGLASS_TITLE" if title is not None else "*HOURGLASS"
        keyword = HourglassKeyword(name, {"hgid": id}, title=title)
        self.add(keyword)
        return keyword

    def add_define_curve(self, lcid: int, title: str | None = None,
                       points=None, header=None) -> Keyword:
        """Add a ``*DEFINE_CURVE`` with id ``lcid``; return the curve object.

        Passing ``title`` emits the ``_TITLE`` variant. ``points`` is an iterable
        of ``(abscissa, ordinate)`` pairs (the curve is empty when omitted).
        ``header`` is an optional mapping of extra header fields -- ``sidr``,
        ``sfa``, ``sfo``, ``offa``, ``offo``, ``dattyp``, ``lcint`` -- merged into
        the header card (``lcid`` always comes from the ``lcid`` argument).

        Further edits use the returned curve's own API, e.g. ``curve.add_point(x,
        y)``, ``curve.set_points(pairs)`` or ``curve.scale_y(2.0)``.
        """
        from ...core.table import TableBody
        from ...keywords.define import DefineCurveKeyword

        hdr = dict(header or {})
        hdr["lcid"] = int(lcid)
        name = "*DEFINE_CURVE_TITLE" if title is not None else "*DEFINE_CURVE"
        empty = TableBody.from_columns(DefineCurveKeyword.POINT_FIELDS, {"a": [], "o": []})
        curve = DefineCurveKeyword(name, hdr, empty, title=title)
        if points:
            curve.set_points(points)
        self.add(curve)
        return curve

    def add_load_shell_set(self, id: int, esid: int, lcid: int, sf: float,
                        at: float = 0.0, heading: str = "") -> Keyword:
        """Add a ``*LOAD_SHELL_SET_ID`` (one shell-set pressure load); return it.

        Applies the distributed pressure defined by load curve ``lcid`` (scaled by
        ``sf``, with arrival time ``at``) over the shell set ``esid``. The load is
        named by ``id`` and ``heading`` (the ``_ID`` option). Each call creates its
        own keyword; add more rows to the returned object via its ``rows`` table.
        """
        from ...core.table import TableBody
        from ...keywords.load import LoadShellKeyword

        rows = TableBody.from_columns(LoadShellKeyword.FIELDS, {
            "eid": [int(esid)], "lcid": [int(lcid)],
            "sf": [float(sf)], "at": [float(at)]})
        keyword = LoadShellKeyword("*LOAD_SHELL_SET_ID", rows, int(id), heading)
        self.add(keyword)
        return keyword

    # -- *CONSTRAINED_* factory helpers ------------------------------------ #

    def add_constrained_nodal_rigid_body(self, pid: int, nsid: int,
                                         title: str | None = None) -> Keyword:
        """Add a ``*CONSTRAINED_NODAL_RIGID_BODY`` (rigid body from node set ``nsid``).

        ``pid`` is the rigid-body part id. Optional fields (``cid``, ``pnode``,
        ``iprt`` ...) are set on the returned object as attributes.
        """
        from ...keywords.constrained import ConstrainedNodalRigidBodyKeyword

        name = "*CONSTRAINED_NODAL_RIGID_BODY" + ("_TITLE" if title is not None else "")
        keyword = ConstrainedNodalRigidBodyKeyword(
            name, {"pid": int(pid), "nsid": int(nsid)}, title=title)
        self.add(keyword)
        return keyword

    def add_constrained_extra_nodes(self, pid: int, nid: int, option_set: bool = False,
                                    title: str | None = None) -> Keyword:
        """Add a ``*CONSTRAINED_EXTRA_NODES_NODE`` (or ``_SET``) to rigid body ``pid``.

        ``nid`` is the extra node added to the rigid body. With ``option_set=True``
        the ``_SET`` variant is written and ``nid`` is treated as a ``*SET_NODE`` id
        (the ``NSID`` field) instead.
        """
        from ...keywords.constrained import (
            ConstrainedExtraNodesNodeKeyword,
            ConstrainedExtraNodesSetKeyword,
        )

        suffix = "_TITLE" if title is not None else ""
        if option_set:
            keyword = ConstrainedExtraNodesSetKeyword(
                "*CONSTRAINED_EXTRA_NODES_SET" + suffix,
                {"pid": int(pid), "nsid": int(nid)}, title=title)
        else:
            keyword = ConstrainedExtraNodesNodeKeyword(
                "*CONSTRAINED_EXTRA_NODES_NODE" + suffix,
                {"pid": int(pid), "nid": int(nid)}, title=title)
        self.add(keyword)
        return keyword

    def add_constrained_rigid_bodies(self, pidl: int, pidc: int, iflag: int = 0,
                                     part_set: bool = False) -> Keyword:
        """Add a ``*CONSTRAINED_RIGID_BODIES`` merge (``pidc`` into lead ``pidl``).

        ``part_set=True`` emits the ``_SET`` option (``pidc`` is then a part-set id).
        """
        from ...keywords.constrained import ConstrainedRigidBodiesKeyword

        name = "*CONSTRAINED_RIGID_BODIES" + ("_SET" if part_set else "")
        keyword = ConstrainedRigidBodiesKeyword(
            name, {"pidl": int(pidl), "pidc": int(pidc), "iflag": int(iflag)})
        self.add(keyword)
        return keyword

    def add_constrained_joint(self, joint_type: str, nodes, rps: float = 0.0,
                              damp: float = 0.0, title: str | None = None) -> Keyword:
        """Add a ``*CONSTRAINED_JOINT_<joint_type>`` (e.g. ``"SPHERICAL"``).

        ``nodes`` are the joint nodes ``N1..N6`` (as many as the joint type needs);
        ``rps`` is the penalty stiffness scale and ``damp`` the damping scale.
        """
        from ...keywords.constrained import ConstrainedJointKeyword

        name = ("*CONSTRAINED_JOINT_" + str(joint_type).upper()
                + ("_TITLE" if title is not None else ""))
        values = {f"n{i}": int(n) for i, n in enumerate(nodes[:6], start=1)}
        values["rps"], values["damp"] = float(rps), float(damp)
        keyword = ConstrainedJointKeyword(name, values, title=title)
        self.add(keyword)
        return keyword

    def add_constrained_interpolation(self, icid: int, dnid: int, ddof: int = 123456,
                                      ityp: int = 0, cidd: int = 0,
                                      local: bool = False) -> Keyword:
        """Add a ``*CONSTRAINED_INTERPOLATION`` (dependent node ``dnid``).

        ``ddof`` are the constrained dependent DoFs, ``cidd`` an optional local
        coordinate system and ``ityp`` what INID names (0 a node / 1 a node set).
        ``local=True`` emits the ``_LOCAL`` option. Independent-node cards are
        added afterwards through the returned object's ``independent`` records.
        """
        from ...keywords.constrained import ConstrainedInterpolationKeyword

        name = "*CONSTRAINED_INTERPOLATION" + ("_LOCAL" if local else "")
        keyword = ConstrainedInterpolationKeyword(
            name, {"icid": int(icid), "dnid": int(dnid), "ddof": int(ddof),
                   "cidd": int(cidd), "ityp": int(ityp)})
        self.add(keyword)
        return keyword

    def add_constrained_joint_stiffness(self, jsid: int, pida: int, pidb: int,
                                        jid: int = 0, subtype: str = "GENERALIZED",
                                        title: str | None = None) -> Keyword:
        """Add a ``*CONSTRAINED_JOINT_STIFFNESS_<subtype>`` between parts ``pida``/``pidb``.

        ``subtype`` selects the stiffness form (``"GENERALIZED"``,
        ``"TRANSLATIONAL"`` ...). The stiffness / stop-angle cards are added
        afterwards through the returned object's ``extra`` cards.
        """
        from ...keywords.constrained import ConstrainedJointStiffnessKeyword

        name = ("*CONSTRAINED_JOINT_STIFFNESS_" + str(subtype).upper()
                + ("_TITLE" if title is not None else ""))
        keyword = ConstrainedJointStiffnessKeyword(
            name, {"jsid": int(jsid), "pida": int(pida), "pidb": int(pidb),
                   "jid": int(jid)}, title=title)
        self.add(keyword)
        return keyword

    # -- misc factory helpers ---------------------------------------------- #

    def add_define_coordinates(self, cid: int, title: str | None = None) -> Keyword:
        """Add a ``*DEFINE_COORDINATE_NODES`` (coordinate system from 3 nodes); return it.

        Set the defining nodes on the returned object as attributes, e.g.
        ``c.n1 = 1; c.n2 = 2; c.n3 = 3``.
        """
        from ...keywords.define import DefineCoordinateNodesKeyword

        name = "*DEFINE_COORDINATE_NODES" + ("_TITLE" if title is not None else "")
        keyword = DefineCoordinateNodesKeyword(name, {"cid": int(cid)}, title=title)
        self.add(keyword)
        return keyword

    def add_database_cross_section(self, csid: int, title: str | None = None) -> Keyword:
        """Add a ``*DATABASE_CROSS_SECTION_SET_ID`` (section from sets); return it.

        The ``_ID`` variant is used so the section carries the id ``csid`` and the
        ``title`` heading. Set the referenced sets on the returned object, e.g.
        ``cs["nsid"] = 10`` (node set) / ``cs["ssid"] = 20`` (segment set).
        """
        from ...keywords.database import DatabaseCrossSectionSet

        keyword = DatabaseCrossSectionSet(
            "*DATABASE_CROSS_SECTION_SET_ID", {}, csid=int(csid), heading=(title or ""))
        self.add(keyword)
        return keyword

    def add_initial_foam_ref_geo(self) -> Keyword:
        """Add an empty ``*INITIAL_FOAM_REFERENCE_GEOMETRY``; return it.

        Populate it via the returned object's ``add_reference_node(nid, x, y, z)``
        (chainable).
        """
        from ...keywords.initial import InitialFoamReferenceGeometryKeyword

        keyword = InitialFoamReferenceGeometryKeyword("*INITIAL_FOAM_REFERENCE_GEOMETRY")
        self.add(keyword)
        return keyword

    def add_airbag_reference_geometry(self, *, birth: float | None = None,
                                      rdt: bool = False, id: int | None = None,
                                      sx: float = 1.0, sy: float = 1.0, sz: float = 1.0,
                                      nido: int | None = None, iout: int = 0) -> Keyword:
        """Add an empty ``*AIRBAG_REFERENCE_GEOMETRY``; return it.

        Populate it via the returned object's ``add_reference_node(nid, x, y, z)``
        (chainable). The keyword options follow the arguments given: ``birth``
        selects ``_BIRTH`` (and sets the birth time), ``rdt`` selects ``_RDT``,
        and ``id`` selects ``_ID`` (with the scale factors ``sx``/``sy``/``sz``,
        the origin node ``nido`` and the output flag ``iout``). The suffix order
        is ``_BIRTH_RDT_ID``, as the manual lists the options.
        """
        from ...keywords.airbag import AirbagReferenceGeometryKeyword

        name = "*AIRBAG_REFERENCE_GEOMETRY"
        if birth is not None:
            name += "_BIRTH"
        if rdt:
            name += "_RDT"
        values = {}
        if id is not None:
            name += "_ID"
            values = {"id": int(id), "sx": float(sx), "sy": float(sy), "sz": float(sz),
                      "nido": None if nido is None else int(nido), "iout": int(iout)}
        keyword = AirbagReferenceGeometryKeyword(name, None, values, birth)
        self.add(keyword)
        return keyword

    def add_sensor_define_force(self, sensid: int, ftype: str, typeid: int,
                                vid: str, crd: int = 0) -> Keyword:
        """Add a ``*SENSOR_DEFINE_FORCE`` force-transducer sensor; return it.

        ``ftype`` / ``vid`` are the alphanumeric force type / component (e.g.
        ``"CONTACT"`` / ``"XMOMENT"``), ``typeid`` the referenced entity id and
        ``crd`` an optional coordinate system.
        """
        from ...keywords.sensor import SensorDefineForceKeyword

        keyword = SensorDefineForceKeyword("*SENSOR_DEFINE_FORCE", {
            "sensid": int(sensid), "ftype": str(ftype), "typeid": int(typeid),
            "vid": str(vid), "crd": int(crd)})
        self.add(keyword)
        return keyword

    @property
    def groups(self) -> list[Keyword]:
        """All ``*GROUP`` keywords (the LS-PrePost groups written after ``*END``)."""
        from ...keywords.group import GroupKeyword

        return [kw for kw in self.keywords if isinstance(kw, GroupKeyword)]

    def add_group(self, gid: int, name: str = "", part_ranges=None, *,
                  parts=None) -> Keyword:
        """Add a ``*GROUP`` with id ``gid`` and display name ``name``; return it.

        ``part_ranges`` is an iterable of inclusive ``(lo, hi)`` part-id ranges,
        ``parts`` one of part ids (both may be given). The writer emits
        ``*GROUP`` blocks after ``*END``. Change the members later with
        ``group.add_parts`` / ``group.remove_parts``.
        """
        from ...keywords.group import GroupKeyword

        keyword = GroupKeyword("*GROUP", name, gid, part_ranges or [])
        if parts is not None:
            keyword.add_parts(parts)
        self.add(keyword)
        return keyword

    def free_group_id(self) -> int:
        """The next ``*GROUP`` id no group uses (one above the highest)."""
        return max((g.gid for g in self.groups), default=0) + 1

    def groups_of_part(self, pid: int) -> list[Keyword]:
        """The ``*GROUP`` keywords part ``pid`` is in, in deck order."""
        return [g for g in self.groups if g.contains_part(pid)]

    def remove_parts(self, parts):
        """Remove parts and what belonged to them alone; return a ``PartRemoval``.

        Their elements and ``*PART`` cards; their ids from list sets; their
        section, material, hourglass and nodes when nothing else refers to them.
        A contact, constraint or rigid body naming a part directly is left and
        listed in ``remaining`` -- check it before writing. See
        :mod:`~HBMToolbox.DynaParser.model.removal`.
        """
        from ..removal import remove_parts

        return remove_parts(self, parts)

    def reduce(self, parts=None, part_sets=None, elements=None, element_sets=None,
               solids=None, shells=None, discretes=None):
        """Return a self-contained sub-deck built around the given seed entities.

        The seed may be parts (``parts``), ``*SET_PART`` ids (``part_sets``),
        typed elements (``solids`` / ``shells`` / ``discretes``), element ids
        (``elements``) or shell/solid element-set ids (``element_sets``). The
        result contains the seed elements, their nodes, the parts / sections /
        materials / hourglasses / eos / curves / tables / parameters they need
        (downstream), and the sets / contacts / cross sections / coordinate
        systems / dampings that point at the kept entities and resolve entirely
        within the result (upstream).

        ``parts`` / ``part_sets`` keep the whole of those parts. ``solids`` /
        ``shells`` / ``discretes`` keep exactly those elements but bring their
        owning parts in **whole** -- everything referencing the part comes along,
        then the part is trimmed to the seed elements. ``elements`` /
        ``element_sets`` keep the elements without their part's references. See
        :class:`~HBMToolbox.DynaParser.model.reduce.ModelReducer`.
        """
        from ..reduce import ModelReducer

        return ModelReducer(self.graph).reduce(
            parts=parts, part_sets=part_sets, elements=elements,
            element_sets=element_sets, solids=solids, shells=shells,
            discretes=discretes)

    def have_primer_treefile(self) -> bool:
        """True if the deck carries a PRIMER "tree file" (post-``*END`` dummy data)."""
        from ...keywords.primer import _PrimerKeyword

        return any(isinstance(kw, _PrimerKeyword) for kw in self.keywords)

    def add_primer_dummy(self, label: int, title: str = "", *, include=None):
        """Frame a new PRIMER dummy in this deck; return its
        :class:`~HBMToolbox.DynaParser.model.primer.PrimerDummy`.

        The way in for a model that has no tree at all -- which is most of them,
        and the case a tree editor starts from.
        :meth:`get_primer_treefile` answers ``None`` there, so there is no view to
        call :meth:`~HBMToolbox.DynaParser.model.primer.PrimerTreeFile.add_dummy`
        on; this makes one and adds to it. With a tree already present it is the
        same call as that one.

        The frame starts empty: give it an H-point, units and assemblies through
        the returned dummy. It exports after ``*END`` like the rest of a tree,
        because that is where LS-DYNA tolerates it and where PRIMER looks.

        ``include`` chooses the file it goes in (the master by default). Any file
        of the deck will do: post-``*END`` keywords are written at the end of the
        file they belong to.

        Examples
        --------
        >>> from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
        >>> from HBMToolbox.DynaParser import Deck
        >>> deck = Deck()
        >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
        >>> deck.add(EndMarker.from_block("*END", "*END", []))
        >>> dummy = deck.add_primer_dummy(1, "THUMS AM50")
        >>> _ = dummy.set_units("te", "mm", "s")
        >>> _ = dummy.add_assembly(10, "Pelvis")
        >>> [kw.name for kw in deck.keywords]
        ['*KEYWORD', '*END', '*DUMMY_START', '*UNITS', '*ASSEMBLY', '*DUMMY_END']
        """
        from ..primer import PrimerTreeFile, primer_keywords

        tree = PrimerTreeFile(primer_keywords(self), deck=self)
        return tree.add_dummy(label, title, include=include)

    def get_primer_treefile(self):
        """The deck's PRIMER tree as a
        :class:`~HBMToolbox.DynaParser.model.primer.PrimerTreeFile`, or ``None``.

        Groups the ``*DUMMY_START`` ... ``*DUMMY_END`` positioning keywords (see
        :mod:`HBMToolbox.DynaParser.keywords.primer`) into one dummy per frame.
        Returns ``None`` when the deck has no tree (see :meth:`have_primer_treefile`).
        """
        from ..primer import PrimerTreeFile, primer_keywords

        keywords = primer_keywords(self)
        return PrimerTreeFile(keywords, deck=self) if keywords else None
