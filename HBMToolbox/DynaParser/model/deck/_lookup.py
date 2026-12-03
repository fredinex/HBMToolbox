"""Deck methods: finding keywords and elements: parts, sections, materials, curves,
coordinate systems, constraints, single elements, and the
part <-> element <-> node links.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

import numbers

import numpy as np

from ...core.keyword import Keyword
from ._common import Element


class LookupMixin:
    """Finding keywords and elements: parts, sections, materials, curves,
    coordinate systems, constraints, single elements, and the
    part <-> element <-> node links."""

    # -- parts / sections / materials ---------------------------------------- #

    def part(self, pid: int):
        """The ``*PART`` with id ``pid`` (or ``None`` if there is none)."""
        return self.graph.parts.get(pid)

    @property
    def parts(self) -> list[Keyword]:
        """All ``*PART`` keywords, in insertion order."""
        return list(self.graph.parts.values())

    @property
    def contacts(self) -> list[Keyword]:
        """All ``*CONTACT_*`` interfaces, in file order.

        Only the keywords read as a contact interface
        (:class:`~HBMToolbox.DynaParser.keywords.contact.ContactKeyword`), with
        ``_ID`` or without; ``*CONTACT_INTERIOR`` and the other ``*CONTACT_*``
        keywords that are not interfaces are left out.
        """
        from ...keywords.contact import ContactKeyword

        return [kw for kw in self.keywords if isinstance(kw, ContactKeyword)]

    def find_contacts(self, key: int | str) -> list[Keyword]:
        """Every contact interface matching ``key``, in deck order.

        An integer matches the contact id (``cid``, from the ``_ID`` option); a
        ``str`` matches the title (the heading of ``_ID`` / ``_TITLE``),
        compared without surrounding whitespace and ignoring case. A digit
        string is a title, never an id. A contact without an id never matches
        an integer and one with a blank title matches no string, so a contact
        with neither is only reachable through :attr:`contacts`. Ids and titles
        need not be unique, hence a list; :meth:`get_contact` wants exactly
        one. A ``bool``, ``float`` or any other type raises ``TypeError``.
        """
        if isinstance(key, bool):
            raise TypeError(f"a contact is found by id or title, not {key!r}")
        if isinstance(key, numbers.Integral):
            wanted = int(key)
            return [kw for kw in self.contacts if kw.cid is not None and kw.cid == wanted]
        if isinstance(key, str):
            target = key.strip().casefold()
            if not target:
                return []
            return [kw for kw in self.contacts
                    if kw.title is not None and kw.title.strip().casefold() == target]
        raise TypeError(
            f"a contact is found by id (int) or title (str), not {type(key).__name__}")

    def get_contact(self, key: int | str) -> Keyword | None:
        """The contact interface with id or title ``key``, or ``None``.

        See :meth:`find_contacts` for how the key is matched. Raises
        ``ValueError`` when several contacts match.
        """
        found = self.find_contacts(key)
        if len(found) > 1:
            listed = ", ".join(f"{kw.name} {kw.cid if kw.cid is not None else ''}".rstrip()
                               for kw in found)
            raise ValueError(f"{len(found)} contacts match {key!r}: {listed}")
        return found[0] if found else None

    def have_contact(self, key: int | str) -> bool:
        """Whether some contact interface has id or title ``key``.

        Same key rules as :meth:`find_contacts`. True also when several match,
        where :meth:`get_contact` would raise ``ValueError``.
        """
        return bool(self.find_contacts(key))

    def section(self, secid: int):
        """The ``*SECTION_*`` with id ``secid`` (or ``None``), of any modelled kind."""
        return self.graph.sections.get(secid)

    def part_element_family(self, pid: int) -> str | None:
        """The element family part ``pid`` is made of, by its section.

        ``"shell"``, ``"solid"``, ``"tshell"``, ``"beam"``, ``"discrete"`` or
        ``"seatbelt"`` -- the ``*ELEMENT_*`` an element of this part has to be.
        A ``*PART_COMPOSITE`` is shells (it carries its section itself).
        ``None`` for no such part, or a section the deck does not define.
        """
        from ...keywords.part import PartCompositeKeyword

        part = self.graph.parts.get(pid)
        if part is None:
            return None
        if isinstance(part, PartCompositeKeyword):
            return "shell"
        section = self.graph.sections.get(part["secid"])
        return getattr(section, "element_family", None)

    @property
    def sections(self) -> list[Keyword]:
        """All modelled ``*SECTION_*`` keywords, in insertion order.

        Solid, shell, thick shell, beam, discrete and seatbelt; the typed
        accessors below narrow it.
        """
        return list(self.graph.sections.values())

    def solid_section(self, secid: int):
        """The ``*SECTION_SOLID`` with id ``secid`` (or ``None``).

        Like :meth:`section` but returns ``None`` for a shell section of that id.
        """
        from ...keywords.section import SectionSolidKeyword

        section = self.graph.sections.get(secid)
        return section if isinstance(section, SectionSolidKeyword) else None

    def shell_section(self, secid: int):
        """The ``*SECTION_SHELL`` with id ``secid`` (or ``None``).

        Like :meth:`section` but returns ``None`` for a solid section of that id.
        """
        from ...keywords.section import SectionShellKeyword

        section = self.graph.sections.get(secid)
        return section if isinstance(section, SectionShellKeyword) else None

    def tshell_section(self, secid: int):
        """The ``*SECTION_TSHELL`` with id ``secid`` (or ``None``).

        Like :meth:`section` but returns ``None`` for a section of another kind.
        A thick shell is a family of its own: neither :meth:`shell_section` nor
        :meth:`solid_section` returns one, because its formulation is not
        interchangeable with either.
        """
        from ...keywords.section import SectionTshellKeyword

        section = self.graph.sections.get(secid)
        return section if isinstance(section, SectionTshellKeyword) else None

    @property
    def tshell_sections(self) -> list[Keyword]:
        """All ``*SECTION_TSHELL`` keywords, in insertion order."""
        from ...keywords.section import SectionTshellKeyword

        return [s for s in self.graph.sections.values()
                if isinstance(s, SectionTshellKeyword)]

    @property
    def solid_sections(self) -> list[Keyword]:
        """All ``*SECTION_SOLID`` keywords, in insertion order."""
        from ...keywords.section import SectionSolidKeyword

        return [s for s in self.graph.sections.values() if isinstance(s, SectionSolidKeyword)]

    @property
    def shell_sections(self) -> list[Keyword]:
        """All ``*SECTION_SHELL`` keywords, in insertion order."""
        from ...keywords.section import SectionShellKeyword

        return [s for s in self.graph.sections.values() if isinstance(s, SectionShellKeyword)]

    def material(self, mid):
        """The ``*MAT_*`` with id ``mid`` (or ``None`` if there is none).

        ``mid`` may be given as:

        * a numeric id (``deck.material(3)``);
        * a parameter name -- bare or with a sigil -- when the material's id is
          defined by a ``*PARAMETER`` (``deck.material("hm10050")`` /
          ``deck.material("&hm10050")``), or the matching :class:`ParameterRef`;
        * the numeric value a parameter-defined id resolves to
          (``deck.material(5)`` finds a material whose id is ``&hm10050`` when
          ``hm10050 == 5``).

        Matching order: a direct index hit (numeric id or exact ``ParameterRef``),
        then a material whose id is a parameter of that name, then a material
        whose id resolves to the requested numeric value.
        """
        from ...core.field import ParameterRef

        materials = self.graph.materials
        if mid in materials:                       # numeric id or exact ParameterRef
            return materials[mid]

        name, target = None, mid
        if isinstance(mid, ParameterRef):
            name = mid.name
        elif isinstance(mid, str):
            token = mid.strip()
            if token[:1] in ("&", "%"):
                name = token[1:]
            elif token.lstrip("+-").isdigit():
                target = int(token)
            else:
                name = token

        if name is not None:                       # match a &parameter id by name
            for key, keyword in materials.items():
                if isinstance(key, ParameterRef) and key.name == name:
                    return keyword
            try:                                   # else fall back to its resolved value
                target = self.parameters.resolve(name)
            except Exception:                      # noqa: BLE001 -- undefined / bad expr
                return None

        if isinstance(target, (int, float)) and not isinstance(target, bool):
            params = self.parameters
            wanted = int(target)
            for key, keyword in materials.items():
                if self._mid_as_int(key, params) == wanted:
                    return keyword
        return None

    @staticmethod
    def _mid_as_int(key, params):
        """Resolve a material index key (int or ``ParameterRef``) to an int, or None."""
        from ...core.field import ParameterRef

        if isinstance(key, ParameterRef):
            try:
                key = params.resolve_ref(key)      # keeps a "-&mid"'s sign
            except Exception:                      # noqa: BLE001 -- undefined / bad expr
                return None
        if isinstance(key, bool):
            return None
        if isinstance(key, (int, float)):
            return int(key)
        return None

    @property
    def materials(self) -> list[Keyword]:
        """All material definitions, in insertion order.

        One per MID: a ``*MAT_ADD_*`` card extends a material rather than
        defining one, and is reached through :meth:`get_materials` or the
        graph's ``material_extensions``.
        """
        return list(self.graph.materials.values())

    def hourglass(self, hgid: int):
        """The ``*HOURGLASS`` with id ``hgid`` (or ``None`` if there is none)."""
        return self.graph.hourglasses.get(hgid)

    @property
    def hourglasses(self) -> list[Keyword]:
        """All ``*HOURGLASS`` keywords, in insertion order."""
        return list(self.graph.hourglasses.values())

    #: What :meth:`parts_using` can be asked about: the ``*PART`` field naming it.
    _PART_FIELDS = {"section": "secid", "material": "mid", "hourglass": "hgid"}

    def definition(self, kind: str, ident) -> Keyword | None:
        r"""The keyword that defines id ``ident`` of ``kind`` -- a coordinate
        system (``"coordinate"``), a vector, a material, a contact, a sensor
        ... -- or ``None`` when the deck has none (or keeps the keyword that
        would define it as text only: ``*DEFINE_BOX``).

        ``kind`` is the id registry's name for it (``ids.COORDINATE``,
        ``ids.VECTOR`` ...). Found by the keyword's own id field, so a
        ``*DEFINE_COORDINATE_NODES`` and a ``*DEFINE_COORDINATE_SYSTEM``
        answer alike; a block that defines its ids in a column (``*NODE``,
        an element block) is not looked into -- a node or element is no
        keyword of its own. A ``&parameter`` id is resolved before the ids are
        compared. The last definition wins, as LS-DYNA reads it.

        >>> from HBMToolbox import DynaParser
        >>> deck = DynaParser.read_string(
        ...     "*KEYWORD\n*DEFINE_VECTOR\n         4       0.0       0.0       0.0"
        ...     "       1.0       0.0       0.0\n*END\n")
        >>> deck.definition("vector", 4).name
        '*DEFINE_VECTOR'
        >>> deck.definition("vector", 5) is None
        True
        """
        from .. import ids

        try:
            wanted = int(ident)
        except (TypeError, ValueError):
            return None
        bulk = (ids.ColumnRef, ids.ArrayRef, ids.RecordRef, ids.ConnectivityRef)
        params = self.parameters
        found = None
        for kw in self.keywords:
            for ref in ids.refs_for(kw) or ():
                if (ref.role != ids.DEFINES or ref.kind != kind or isinstance(ref, bulk)
                        or not getattr(ref, "scalar", False)):
                    continue
                try:
                    value = ref.read_one(kw)
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
                if getattr(value, "name", None) is not None:      # a &parameter
                    try:
                        value = params.resolve(value.name)
                    except Exception:  # noqa: BLE001 -- undefined: no match
                        continue
                if isinstance(value, numbers.Number) and int(value) == wanted:
                    found = kw
        return found

    def parts_using(self, kind: str, ident) -> list[int]:
        """The ids of the parts whose ``*PART`` names section, material or
        hourglass ``ident`` -- ``kind`` is ``"section"``, ``"material"`` or
        ``"hourglass"``.

        A ``&parameter`` on either side is resolved before the ids are
        compared. A composite part (``*PART_COMPOSITE``) uses the materials
        of its layers, and has no section.

        Examples
        --------
        >>> from HBMToolbox import DynaParser
        >>> deck = DynaParser.read_string(
        ...     "*KEYWORD\\n*PART\\none\\n         1         5         7\\n"
        ...     "*PART\\ntwo\\n         2         5         8\\n*END\\n")
        >>> deck.parts_using("section", 5), deck.parts_using("material", 8)
        ([1, 2], [2])
        """
        field = self._PART_FIELDS.get(kind)
        if field is None:
            raise ValueError(f"kind must be one of {sorted(self._PART_FIELDS)}, "
                             f"not {kind!r}")
        wanted = self.resolve_id(ident)
        if wanted is None:
            return []
        found = []
        for part in self.parts:
            named = (part.material_ids if field == "mid" and part.values.get("mid") is None
                     else (part.values.get(field),))
            if any(self.resolve_id(value) == wanted for value in named):
                found.append(part.pid)
        return found

    def resolve_id(self, value) -> int | None:
        """``value`` -- an id, or a parameter naming one (a ``ParameterRef``,
        or ``&name`` as a string) -- as an int, or ``None`` (no id, an
        undefined parameter, a value that is no whole number).

        Any id field may hold a ``&parameter``; what looks an id up (by part,
        section, material, curve, set ...) compares ``resolve_id`` of both
        sides, never the field as stored::

            deck.resolve_id(part.values["pid"])     # &p1 -> 1
        """
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)                      # a plain id: no parameter to look up
        try:
            if isinstance(value, str):
                token = value.strip()
                value = (self.parameters.resolve(token[1:]) if token[:1] in ("&", "%")
                         else int(token))
            value = self.resolve(value)
        except Exception:                          # noqa: BLE001 -- undefined / bad expr
            return None
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return None
        if not float(value).is_integer():          # 1.5 names no id
            return None
        return int(value)

    def find_history_node_id(self, label: str) -> int | None:
        """Node id of the history-node entry labelled ``label``.

        Scans every ``*DATABASE_HISTORY_NODE_ID`` and
        ``*DATABASE_HISTORY_NODE_LOCAL_ID`` keyword for an entry whose heading
        matches ``label`` (compared without surrounding whitespace, case
        insensitively) and returns its node id, or ``None`` if none match. The
        first match wins when a label is repeated. Both forms are searched
        because they label a node the same way -- ``_LOCAL_ID`` only adds the
        coordinate system its output is written in.
        """
        from ...keywords.database import DatabaseHistoryNodeId, DatabaseHistoryNodeLocalId

        target = label.strip().casefold()
        for keyword in self.keywords:
            # The id is the first field of a record and the heading the last in
            # both layouts -- (nid, heading) and (nid, cid, ref, hfo, heading).
            if isinstance(keyword, (DatabaseHistoryNodeId, DatabaseHistoryNodeLocalId)):
                for record in keyword.entries:
                    if record[-1].strip().casefold() == target:
                        return int(record[0])
        return None

    def get_nodes(self) -> dict[int, list[float]]:
        """All nodes as a ``{nid: [x, y, z]}`` mapping (across every ``*NODE``)."""
        nids, xyz = self.geometry.node_coordinate_table()
        # One bulk .tolist() per array (vectorised, in C) instead of one per row --
        # ~3x faster on large decks. nids.tolist() already yields native Python
        # ints, so no per-row int() cast is needed either.
        return dict(zip(nids.tolist(), xyz.tolist(), strict=True))

    def get_parts(self) -> dict[int, Keyword]:
        """All ``*PART`` keywords as a ``{pid: PartKeyword}`` mapping (a
        ``&parameter`` pid under the id it stands for; one that names none is
        left out)."""
        found = {}
        for part in self.parts:
            pid = self.resolve_id(part.values.get("pid"))
            if pid is not None:
                found[pid] = part
        return found

    _ELEMENT_KINDS = {
        "shell": "ElementShellKeyword",
        "solid": "ElementSolidKeyword",
        "tshell": "ElementTshellKeyword",
        "beam": "ElementBeamKeyword",
        "discrete": "ElementDiscreteKeyword",
        "mass": "ElementMassKeyword",
    }

    def get_elements(self, kind: str) -> dict[int, list[int]]:
        """Elements of ``kind`` as a ``{eid: [node ids]}`` mapping.

        ``kind`` is one of ``"shell"``, ``"solid"``, ``"tshell"``, ``"beam"``,
        ``"discrete"`` or
        ``"mass"``. Connectivity is returned with the trailing zero padding of
        degenerate elements (tris, tets) removed, so a triangular shell yields
        three node ids and a quad four.
        """
        from ...keywords import element as _element

        key = str(kind).lower()
        if key not in self._ELEMENT_KINDS:
            raise ValueError(
                f"unknown element kind {kind!r}; expected one of "
                f"{sorted(self._ELEMENT_KINDS)}")
        cls = getattr(_element, self._ELEMENT_KINDS[key])
        result: dict[int, list[int]] = {}
        for keyword in self._by_type.get(cls, ()):
            for eid, row in zip(keyword.ids.tolist(),
                                keyword.connectivity.tolist(), strict=True):
                result[int(eid)] = [int(n) for n in row if n != 0]
        return result

    def get_materials(self, mat_type: str) -> dict[int, Keyword]:
        """Materials of one type as a ``{mid: MaterialKeyword}`` mapping.

        ``mat_type`` names the card with or without the leading ``*`` (e.g.
        ``"MAT_ELASTIC"`` or ``"*MAT_ELASTIC"``); the ``_TITLE`` option is matched
        too, so titled and untitled cards of the type are both returned.
        """
        def base(name: str) -> str:
            name = name.upper().lstrip("*")
            return name[:-6] if name.endswith("_TITLE") else name

        want = base(mat_type)
        # Over every card rather than :attr:`materials`, so the ``*MAT_ADD_*``
        # cards -- which extend a material and are not in that index -- can be
        # asked for by type too.
        return {int(m.mid): m for m in self.keywords
                if m.name.upper().startswith("*MAT_") and getattr(m, "mid", None) is not None
                and base(m.name) == want}

    @staticmethod
    def _field_id(keyword, field):
        """The value of ``field`` from a keyword's ``values``/``header`` dict."""
        for attr in ("values", "header"):
            table = getattr(keyword, attr, None)
            if isinstance(table, dict) and field in table:
                return table[field]
        return getattr(keyword, field, None)

    @staticmethod
    def _as_key(value):
        """Coerce an id to ``int`` for use as a dict key (leave others as-is)."""
        try:
            return int(value)
        except (TypeError, ValueError):
            return value

    _CONSTRAINED_KINDS = {
        "interpolation": ("ConstrainedInterpolationKeyword", "icid"),
        "joint_stiffness": ("ConstrainedJointStiffnessKeyword", "jsid"),
        "rigid_body": ("ConstrainedRigidBodiesKeyword", "pidc"),
        "rigid_bodies": ("ConstrainedRigidBodiesKeyword", "pidc"),
        "nodal_rigid_body": ("ConstrainedNodalRigidBodyKeyword", "pid"),
    }
    _CONSTRAINED_EXTRA_NODES = ("ConstrainedExtraNodesNodeKeyword",
                                "ConstrainedExtraNodesSetKeyword")

    def get_constrained(self, kind: str):
        """Constrained keywords of ``kind`` keyed by their id.

        ``kind`` is one of ``"INTERPOLATION"`` (keyed by ICID),
        ``"JOINT_STIFFNESS"`` (keyed by JSID), ``"RIGID_BODY"`` (a
        ``*CONSTRAINED_RIGID_BODIES`` merge, keyed by the constrained part PIDC) or
        ``"NODAL_RIGID_BODY"`` (keyed by the rigid-body part PID) -- each returning
        a ``{id: keyword}`` map. Every option variant (``_LOCAL``, the
        joint-stiffness subtypes, ``_SET``, ``_TITLE``) is included.

        ``"EXTRA_NODES"`` is special: a rigid body may carry many
        ``*CONSTRAINED_EXTRA_NODES_NODE`` / ``_SET`` cards, so it returns
        ``{pid: [keyword, ...]}`` grouped by the rigid-body PID instead.
        """
        from ...keywords import constrained as _constrained

        key = str(kind).lower()
        if key in ("extra_nodes", "extra_node"):
            classes = tuple(getattr(_constrained, n)
                            for n in self._CONSTRAINED_EXTRA_NODES)
            grouped: dict = {}
            for kw in self.keywords:
                if isinstance(kw, classes):
                    grouped.setdefault(self._as_key(self._field_id(kw, "pid")), []).append(kw)
            return grouped

        if key not in self._CONSTRAINED_KINDS:
            raise ValueError(
                f"unknown constrained kind {kind!r}; expected one of "
                "'INTERPOLATION', 'JOINT_STIFFNESS', 'RIGID_BODY', "
                "'NODAL_RIGID_BODY', 'EXTRA_NODES'")
        cls_name, field = self._CONSTRAINED_KINDS[key]
        cls = getattr(_constrained, cls_name)
        return {self._as_key(self._field_id(kw, field)): kw
                for kw in self.keywords if isinstance(kw, cls)}

    def interpolation_nodes(self, kw) -> tuple[int | None, np.ndarray, list]:
        """``(dependent node, independent node ids, unresolved)`` of a
        ``*CONSTRAINED_INTERPOLATION``.

        With ITYP = 1 each INID is a node set, expanded through the deck's sets
        (every form, :meth:`evaluate_set`); the ids come back unique, sorted.
        ``unresolved`` lists what could not be read: a ``&parameter`` left as
        such, a node set the deck does not define. The dependent node is
        ``None`` when DNID is not a plain integer.
        """
        dnid = kw.values.get("dnid")
        dnid = int(dnid) if isinstance(dnid, numbers.Integral) else None
        ids: list[int] = []
        unresolved: list = []
        sets = kw.node_sets
        for record in kw.independent:
            inid = record.get("inid")
            if not isinstance(inid, numbers.Integral) or isinstance(inid, bool):
                if inid is not None:
                    unresolved.append(inid)
                continue
            if not sets:
                ids.append(int(inid))
                continue
            found = self.graph.node_sets.get(int(inid))
            if found is None:
                unresolved.append(f"node set {int(inid)}")
                continue
            ids.extend(int(n) for n in np.asarray(found.ids).ravel())
        from ...._arrays import sorted_unique

        return dnid, sorted_unique(np.asarray(ids, dtype=np.int64)), unresolved

    #: Set kinds (:mod:`~HBMToolbox.DynaParser.model.ids`) and what
    #: :meth:`evaluate_set` calls them; a segment set is read apart.
    _FOOTPRINT_SETS = {"node_set": "node", "part_set": "part", "shell_set": "shell",
                       "solid_set": "solid", "beam_set": "beam"}

    def footprint(self, kw) -> dict:
        """What of the model ``kw`` stands on: ``{"nodes": ids, "parts": ids,
        "elements": {family: ids}, "unresolved": [text, ...]}`` (ids sorted,
        unique ``int64`` arrays; families ``"shell"`` / ``"solid"`` /
        ``"beam"``).

        A set its members, every form expanded (:meth:`evaluate_set`; a
        segment set its segments' nodes). A ``*PART`` its own part (a keyword
        defining a part id, such as a nodal rigid body, that part too); a material,
        section or hourglass definition the parts using it. Any other keyword
        what its declared id references name (:func:`~HBMToolbox.DynaParser.model.ids.refs_for`):
        nodes, node sets, parts, part sets, element sets, segment sets -- a
        contact its sides by their types, a constraint or a boundary its
        nodes. An element block or ``*NODE`` gives its parts only, not every
        node it holds. ``unresolved``: a set the deck does not define, an id
        left as a ``&parameter``; a keyword without id declarations stands on
        nothing.
        """
        from ...._arrays import sorted_unique
        from .. import ids as idk

        nodes: list = []
        parts: list = []
        elements: dict[str, list] = {}
        unresolved: list[str] = []
        refs = idk.refs_for(kw) or ()

        def plain(values) -> list[int]:
            if values is None:
                return []
            out = []
            for value in np.asarray(values).ravel().tolist():
                if isinstance(value, numbers.Integral) and not isinstance(value, bool):
                    if value > 0:
                        out.append(int(value))
                elif value is not None:
                    unresolved.append(str(value))
            return out

        def add_set(kind: str, sid: int) -> None:
            if kind == idk.SEGMENT_SET:
                found = self.graph.segment_sets.get(sid)
                if found is None:
                    unresolved.append(f"segment set {sid}")
                    return
                body = found.segments
                for column in ("n1", "n2", "n3", "n4"):
                    nodes.extend(plain(body.column(column)))
                return
            family = self._FOOTPRINT_SETS[kind]
            found = self.evaluate_set(sid, kind=family)
            if found is None:
                unresolved.append(f"{family} set {sid}")
                return
            ids = plain(found.ids)
            if family == "node":
                nodes.extend(ids)
            elif family == "part":
                parts.extend(ids)
            else:
                elements.setdefault(family, []).extend(ids)

        def read(ref) -> list[int]:
            try:
                return plain(ref.read(kw))
            except (AttributeError, TypeError, ValueError, KeyError, IndexError):
                return []

        defines = {ref.kind: ref for ref in refs if ref.role == idk.DEFINES}
        own_set = next((k for k in (*self._FOOTPRINT_SETS, idk.SEGMENT_SET) if k in defines),
                       None)
        if own_set is not None:
            for sid in read(defines[own_set])[:1]:
                add_set(own_set, sid)
        elif idk.NODE in defines or idk.ELEMENT in defines:
            for ref in refs:                     # bulk geometry: its parts only
                if ref.role == idk.REFERENCES and ref.kind == idk.PART:
                    parts.extend(read(ref))
        elif any(k in defines for k in (idk.MATERIAL, idk.SECTION, idk.HOURGLASS)):
            kind = next(k for k in (idk.MATERIAL, idk.SECTION, idk.HOURGLASS) if k in defines)
            for ident in read(defines[kind])[:1]:
                parts.extend(int(p) for p in self.parts_using(kind, ident))
        else:
            if idk.PART in defines:              # a *PART; a nodal rigid body's PID
                parts.extend(read(defines[idk.PART])[:1])
            for ref in refs:
                if ref.role != idk.REFERENCES:
                    continue
                if ref.kind == idk.NODE:
                    nodes.extend(read(ref))
                elif ref.kind == idk.PART:
                    parts.extend(read(ref))
                elif ref.kind in self._FOOTPRINT_SETS or ref.kind == idk.SEGMENT_SET:
                    for sid in read(ref):
                        add_set(ref.kind, sid)

        def unique(values) -> np.ndarray:
            return sorted_unique(np.asarray(values, dtype=np.int64))

        return {"nodes": unique(nodes), "parts": unique(parts),
                "elements": {family: unique(ids) for family, ids in elements.items() if ids},
                "unresolved": list(dict.fromkeys(unresolved))}

    def get_curves(self) -> dict[int, Keyword]:
        """All ``*DEFINE_CURVE``/``*DEFINE_CURVE_FUNCTION``/``*DEFINE_CURVE_SMOOTH``
        keywords, as ``{lcid: Keyword}``."""
        from ...keywords.define import (
            DefineCurveFunctionKeyword,
            DefineCurveKeyword,
            DefineCurveSmoothKeyword,
        )

        return {self._as_key(kw.lcid): kw for kw in self.keywords
                if isinstance(kw, (DefineCurveKeyword, DefineCurveFunctionKeyword,
                                   DefineCurveSmoothKeyword))}

    def get_coordinates(self) -> dict[int, Keyword]:
        """All ``*DEFINE_COORDINATE_*`` systems as a ``{cid: keyword}`` mapping."""
        return {self._as_key(self._field_id(kw, "cid")): kw for kw in self.keywords
                if kw.name.upper().startswith("*DEFINE_COORDINATE")}

    def get_coordinate(self, title: str) -> Keyword | None:
        """The ``*DEFINE_COORDINATE_*`` system titled ``title``, or ``None``.

        Matches the title of a ``_TITLE`` variant (compared without surrounding
        whitespace, case insensitively); the first match wins when a title is
        repeated. Untitled cards never match -- look those up by id via
        :meth:`get_coordinates`.

        The keyword is returned as parsed, without its defining points resolved:
        a ``*DEFINE_COORDINATE_NODES`` card carries node ids, not coordinates.
        To get the mutually perpendicular local axes, feed the points to
        :class:`~HBMToolbox.Tools.coordinate_system.CoordinateSystem`, which
        resolves node ids against a deck::

            cid = deck.get_coordinate("local system1")
            axes = CoordinateSystem.from_nodes(deck, cid.n1, cid.n2, cid.n3)
        """
        target = title.strip().casefold()
        for kw in self.keywords:
            if not kw.name.upper().startswith("*DEFINE_COORDINATE"):
                continue
            kw_title = getattr(kw, "title", None)
            if kw_title is not None and kw_title.strip().casefold() == target:
                return kw
        return None

    def get_database_cards(self, kind: str) -> list[Keyword]:
        """``*DATABASE_<kind>*`` keywords as a list, in deck order.

        ``kind`` names the database family, e.g. ``"CROSS_SECTION"``,
        ``"HISTORY"``, ``"ASCII"``, ``"BINARY"`` or ``"EXTENT"`` (the leading
        ``*DATABASE_`` is optional); every option variant of the family is
        included. Unlike the id-keyed getters these are returned as a list, since
        most database keywords have no single defining id.
        """
        prefix = "*DATABASE_" + str(kind).upper().lstrip("*").removeprefix("DATABASE_")
        return [kw for kw in self.keywords if kw.name.upper().startswith(prefix)]

    # -- cross-reference helpers (part <-> element <-> node) ---------------- #

    def get_part_elements(self, pid: int) -> list[int]:
        """Element ids belonging to part ``pid`` (all element types), in deck order."""
        from ...keywords.element import _ElementKeyword

        return self.graph._part_element_ids([pid], _ElementKeyword)

    def get_part_nodes(self, pid: int) -> list[int]:
        """Sorted node ids referenced by the elements of part ``pid``."""
        return sorted(self.graph._part_node_ids([pid]))

    def get_element_nodes(self, eid: int) -> list[int]:
        """Connectivity of element ``eid`` as a node-id list (``[]`` if unknown).

        Trailing zero padding of degenerate elements (tris, tets) is removed, so a
        triangular shell yields three node ids and a quad four.

        Takes a bare id, so it is best-effort under a family collision (a shell and a
        solid sharing an id); use :meth:`get_shell` / :meth:`get_solid` / ... when the
        family is known.
        """
        loc = self.graph._find_element(int(eid))
        if loc is None:
            return []
        keyword, row = loc
        return keyword.row_nodes(row)

    def get_element_part_id(self, eid: int) -> int | None:
        """Part id of element ``eid`` (``None`` if the element or its PID is absent).

        Best-effort on a bare id, as :meth:`get_element_nodes`.
        """
        loc = self.graph._find_element(int(eid))
        if loc is None:
            return None
        keyword, row = loc
        if "pid" not in {f.name for f in keyword.FIELDS}:
            return None
        return int(keyword.table.column("pid")[row])

    # -- single element by (family, id) --------------------------------------- #
    def _element_view(self, eid: int, cls) -> Element | None:
        """The :class:`Element` for ``eid`` among the ``cls`` keywords, or ``None``.

        Scans only the keywords of that one family (``self._by_type``), so it never
        returns an element of a different family that happens to share the id.
        """
        target = int(eid)
        has_pid = "pid" in {f.name for f in cls.FIELDS}
        for kw in self._by_type.get(cls, ()):
            rows = np.nonzero(kw.ids == target)[0]
            if len(rows):
                row = int(rows[0])
                nodes = kw.row_nodes(row)
                pid = int(kw.table.column("pid")[row]) if has_pid else None
                return Element(target, kw.kind, pid, nodes, kw, row)
        return None

    def get_shell(self, eid: int) -> Element | None:
        """The ``*ELEMENT_SHELL`` element ``eid`` as an :class:`Element` (or ``None``).

        Unambiguous by family: unlike a bare-id lookup, it never returns a solid or
        beam that happens to share the id. (A part is a single element type, so for
        part-scoped access :meth:`get_part_elements` needs no such split.)
        """
        from ...keywords.element import ElementShellKeyword
        return self._element_view(eid, ElementShellKeyword)

    def get_solid(self, eid: int) -> Element | None:
        """The ``*ELEMENT_SOLID`` element ``eid`` as an :class:`Element` (or ``None``)."""
        from ...keywords.element import ElementSolidKeyword
        return self._element_view(eid, ElementSolidKeyword)

    def get_beam(self, eid: int) -> Element | None:
        """The ``*ELEMENT_BEAM`` element ``eid`` as an :class:`Element` (or ``None``)."""
        from ...keywords.element import ElementBeamKeyword
        return self._element_view(eid, ElementBeamKeyword)

    def get_discrete(self, eid: int) -> Element | None:
        """The ``*ELEMENT_DISCRETE`` element ``eid`` as an :class:`Element` (or ``None``)."""
        from ...keywords.element import ElementDiscreteKeyword
        return self._element_view(eid, ElementDiscreteKeyword)

    def get_mass(self, eid: int) -> Element | None:
        """The ``*ELEMENT_MASS`` element ``eid`` as an :class:`Element` (or ``None``)."""
        from ...keywords.element import ElementMassKeyword
        return self._element_view(eid, ElementMassKeyword)
