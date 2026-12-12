"""Deck methods: new ids, within an include file's label range.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations


class IdsMixin:
    """New ids, within an include file's label range."""

    # PRIMER's $PR_MIN_LABEL / $PR_MAX_LABEL (all items) and $PR_N_EL_MIN_LABEL
    # / $PR_N_EL_MAX_LABEL (nodes and elements) reserve a block of ids for an
    # include file; :mod:`.labels` reads them. ``include`` is the file the item
    # goes into -- an IncludeFile or its name; ``None`` is the master file.

    def label_range(self, kind: str, include=None):
        """The :class:`~.labels.LabelRange` new ``kind`` ids in ``include`` are
        drawn from (inherited from an including file), or ``None``."""
        from ..labels import label_range
        return label_range(self, kind, include)

    def set_label_range(self, include, low: int | None, high: int | None, *,
                        nodes_elements: bool = False) -> None:
        """Give ``include`` (``None``: the master) a label range, written as its
        ``$PR_..._LABEL`` comments -- the ``N_EL`` pair with ``nodes_elements``."""
        from ..labels import _resolve_include, set_label_range
        set_label_range(self, _resolve_include(self, include), low, high,
                        nodes_elements=nodes_elements)

    def id_allocator(self, kind: str, include=None, *, start: int | None = None):
        """An :class:`~.labels.IdAllocator`: new ``kind`` ids for ``include``, one
        after another -- the way to number many new items at once; with ``start``
        the lowest free ids from there on."""
        from ..labels import IdAllocator
        return IdAllocator(self, kind, include, start=start)

    def ids_outside_label_ranges(self):
        """Every file's ids outside the label range it numbers in, per file and
        kind (:class:`~.labels.OutsideLabelRange`); ``[]`` without ranges."""
        from ..labels import ids_outside_ranges
        return ids_outside_ranges(self)

    def renumber_into_range(self, keywords, include=None, *, only=None):
        """Renumber the ids ``keywords`` define outside ``include``'s label range
        into it, references following (:func:`~.labels.renumber_into_range`)."""
        from ..labels import renumber_into_range
        return renumber_into_range(self, keywords, include, only=only)

    def get_new_ids(self, kind: str, count: int, include=None, *,
                    start: int | None = None) -> list[int]:
        """``count`` ids of ``kind`` (an :mod:`.ids` kind: ``"node"``,
        ``"element"``, ``"part"``, ``"node_set"`` ...) that nothing in the model
        uses, inside ``include``'s label range when it has one. ``start``: the
        lowest free ids from there on (e.g. ``12_000_000``), ids in use stepped
        over."""
        return self.id_allocator(kind, include, start=start).take(count)

    def get_new_id(self, kind: str, include=None, *, start: int | None = None) -> int:
        """One id of ``kind`` nothing uses, in ``include``'s label range (see
        :meth:`get_new_ids`)."""
        return self.id_allocator(kind, include, start=start).next()

    def get_new_node_id(self, include=None) -> int:
        return self.get_new_id("node", include)

    def get_new_element_id(self, include=None) -> int:
        """An element id no element of any kind uses -- shells, solids, beams,
        discretes and the rest share one numbering here, so a new shell's id is
        never also a solid's."""
        return self.get_new_id("element", include)

    get_new_shell_id = get_new_solid_id = get_new_beam_id = get_new_element_id
    get_new_discrete_id = get_new_tshell_id = get_new_element_id

    def get_new_part_id(self, include=None) -> int:
        return self.get_new_id("part", include)

    def get_new_material_id(self, include=None) -> int:
        return self.get_new_id("material", include)

    def get_new_section_id(self, include=None) -> int:
        return self.get_new_id("section", include)

    def get_new_hourglass_id(self, include=None) -> int:
        return self.get_new_id("hourglass", include)

    def get_new_curve_id(self, include=None) -> int:
        """A curve id nothing uses -- curves, tables and functions share one."""
        return self.get_new_id("curve", include)

    def get_new_set_id(self, kind: str = "node", include=None) -> int:
        """A ``*SET_<kind>`` id (``"node"``, ``"part"``, ``"shell"``, ``"solid"``,
        ``"beam"``, ``"segment"``, ``"discrete"``) no such set uses."""
        return self.get_new_id(f"{kind.lower()}_set", include)

    def get_new_coordinate_id(self, include=None) -> int:
        return self.get_new_id("coordinate", include)

    def get_new_vector_id(self, include=None) -> int:
        return self.get_new_id("vector", include)

    def renumber_references(self, kind: str, old: int, new: int):
        """Point every card that names ``kind`` id ``old`` at ``new`` instead.

        What changing an id takes besides the card that defines it -- which
        is the caller's to change, and is not touched here: for a part, the
        elements' ``pid``, part sets, contacts and constraints naming it; for
        a material, section or hourglass, the ``*PART`` cards. ``kind`` is an
        id kind of :mod:`~HBMToolbox.DynaParser.model.ids` (``"part"``,
        ``"material"``, ``"section"``, ``"hourglass"``, ...).

        Returns the :class:`~.ids.ReferenceReport` of the places that named
        ``old`` (they name ``new`` now); check ``complete`` -- a field holding a
        ``&parameter`` is reported, not rewritten. The deck's graph is rebuilt
        on its next use.

        Examples
        --------
        >>> from HBMToolbox import DynaParser
        >>> deck = DynaParser.read_string(
        ...     "*KEYWORD\\n*PART\\none\\n         1         5         7\\n*END\\n")
        >>> deck.renumber_references("material", 7, 9).summary()
        '1 place(s) hold material id(s) of 1 asked for'
        >>> deck.part(1).mid
        9
        """
        from .. import ids

        found = ids.find_references(self.keywords, kind, [old])
        holders = list({id(r.keyword): r.keyword for r in found.references}.values())
        if holders and new != old:
            ids.remap_ids(holders, ids.substitute({old: new}), kinds=[kind],
                          roles=[ids.REFERENCES])
        return found
