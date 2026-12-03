"""Deck methods: the run's title, its ``*CONTROL_`` cards and its ``*PARAMETER`` s.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

from ...core.keyword import Keyword


class ControlMixin:
    """The run's title, its ``*CONTROL_`` cards and its ``*PARAMETER`` s."""

    @property
    def title(self) -> str | None:
        """The model title (the ``*TITLE`` heading line), or ``None`` if unset."""
        from ...keywords.control import TitleMarker

        for keyword in self.keywords:
            if isinstance(keyword, TitleMarker):
                return keyword.body_lines[0] if keyword.body_lines else ""
        return None

    def set_title(self, title: str) -> Keyword:
        """Set the model title (the ``*TITLE`` heading line).

        Updates the deck's existing ``*TITLE`` keyword if it has one, otherwise
        creates one and adds it. The writer emits ``*TITLE`` in its canonical
        position (just after ``*KEYWORD``) regardless of insertion order, so the
        title need not be added first.

        Parameters
        ----------
        title : str
            The heading text. A title is a single line; embedded newlines are
            collapsed to spaces.

        Returns
        -------
        Keyword
            The ``*TITLE`` keyword that was updated or created.
        """
        from ...keywords.control import TitleMarker

        line = " ".join(str(title).splitlines()) or str(title)
        for keyword in self.keywords:
            if isinstance(keyword, TitleMarker):
                keyword.body_lines = [line]
                return keyword
        marker = TitleMarker.from_block("*TITLE", "*TITLE", [line])
        self.add(marker)
        return marker

    def add_control_termination(self, endtim: float, **fields) -> Keyword:
        """Add a ``*CONTROL_TERMINATION`` ending the run at ``endtim``; return it.

        ``endtim`` is a *time*, in the deck's own units -- a model built in
        mm/t/s ends at ``0.06`` for 60 ms. The remaining card fields --
        ``endcyc``, ``dtmin``, ``endeng``, ``endmas``, ``nosol`` -- are passed as
        keyword arguments.

        A ``*CONTROL_*`` keyword keeps its cards verbatim rather than as
        attributes, so later edits go through the named-field view, e.g.
        ``term.values.update({"dtmin": 0.001})``.

        Examples
        --------
        >>> from HBMToolbox.DynaParser import Deck
        >>> deck = Deck()
        >>> term = deck.add_control_termination(0.06)
        >>> term.write()
        ['*CONTROL_TERMINATION', '      0.06']
        >>> term.values["endtim"]
        0.06
        """
        from ...keywords.control import ControlTermination

        keyword = ControlTermination("*CONTROL_TERMINATION", [])
        self._check_control_fields(keyword, fields)
        keyword.values.update({"endtim": float(endtim), **fields})
        self.add(keyword)
        return keyword

    @staticmethod
    def _check_control_fields(keyword, fields) -> None:
        unknown = [name for name in fields if name not in keyword.values]
        if unknown:
            raise TypeError(f"{keyword.name} has no field(s): " + ", ".join(sorted(unknown))
                            + "; fields: " + ", ".join(keyword.values))

    def _set_control(self, cls, fields: dict, all_cards: bool) -> list[Keyword]:
        """Give the deck's ``cls`` card ``fields`` (``None`` values are left out),
        adding one when there is none; return the cards set.

        Refuses, changing nothing: a field LS-DYNA does not have; several cards
        without ``all_cards`` (THUMS has two ``*CONTROL_TERMINATION``, in two
        files, and the one read last wins -- which is meant is the caller's to
        say); a field to be set that holds a ``&parameter`` (the parameter is
        what to change, :meth:`set_parameter`).
        """
        from ...core.field import ParameterRef

        fields = {k: v for k, v in fields.items() if v is not None}
        found = list(self._by_type.get(cls, ()))
        probe = found[0] if found else cls(cls.keyword, [])
        self._check_control_fields(probe, fields)

        def where(kw) -> str:
            src = self.get_file_of_keyword(kw)
            return src.filename if src is not None else "the deck"

        if len(found) > 1 and not all_cards:
            listed = "; ".join(f"{where(kw)}: " + ", ".join(
                f"{k} {kw.values.get(k)}" for k in fields) for kw in found)
            raise ValueError(f"{len(found)} {cls.keyword} cards ({listed}) -- say which "
                             "(change it through its values) or pass all_cards=True")
        for kw in found:
            for name in fields:
                if isinstance(kw.values.get(name), ParameterRef):
                    raise ValueError(f"{name} of {cls.keyword} in {where(kw)} is "
                                     f"{kw.values.get(name)}: change the parameter "
                                     "(Deck.set_parameter)")
        if not found:
            self.add(probe)
            found = [probe]
        for keyword in found:
            keyword.values.update(fields)
        return found

    def set_control_termination(self, endtim: float | None = None, *,
                                all_cards: bool = False, **fields) -> list[Keyword]:
        """Set the run's ``*CONTROL_TERMINATION``: change the deck's card, or add
        one where it has none; return the cards set.

        ``endtim`` is a time in the deck's units, as in
        :meth:`add_control_termination`; the other fields -- ``endcyc``,
        ``dtmin``, ``endeng``, ``endmas``, ``nosol`` -- go by name. A field
        not given (or ``None``) keeps the value it has. A new card needs
        ``endtim``.

        A deck holding the card more than once -- an include brought its own,
        and LS-DYNA takes the one read last -- raises ``ValueError`` naming
        them, unless ``all_cards`` sets every one. So does a field to be set
        that holds a ``&parameter``. Nothing is changed when it raises.

        Examples
        --------
        >>> from HBMToolbox.DynaParser import Deck
        >>> deck = Deck()
        >>> [term] = deck.set_control_termination(0.12)
        >>> deck.set_control_termination(0.15, dtmin=0.001)[0].write()
        ['*CONTROL_TERMINATION', '      0.15               0.001']
        """
        from ...keywords.control import ControlTermination

        if endtim is None and not self._by_type.get(ControlTermination):
            raise ValueError("a new *CONTROL_TERMINATION needs endtim")
        if endtim is not None:
            fields["endtim"] = float(endtim)
        return self._set_control(ControlTermination, fields, all_cards)

    def set_control_timestep(self, *, all_cards: bool = False, **fields) -> list[Keyword]:
        """Set the run's ``*CONTROL_TIMESTEP``: change the deck's card, or add
        one where it has none; return the cards set.

        Fields go by name -- card 1 ``dtinit``, ``tssfac``, ``isdo``,
        ``tslimt``, ``dt2ms``, ``lctm``, ``erode``, ``ms1st``; card 2 (mass
        scaling) ``dt2msf``, ``dt2mslc``, ``imscl``, ``rmscl``, ``emscl``,
        ``ihdo``. Times are in the deck's units; ``dt2ms`` negative asks for
        mass scaling to that step. A field not given (or ``None``) keeps its
        value. Several cards, and a field holding a ``&parameter``, are refused
        as in :meth:`set_control_termination` (``all_cards`` sets every one).

        Examples
        --------
        >>> from HBMToolbox.DynaParser import Deck
        >>> deck = Deck()
        >>> deck.set_control_timestep(tssfac=0.9, dt2ms=-1.0e-6)[0].write()
        ['*CONTROL_TIMESTEP', '                 0.9                        -1e-06']
        """
        from ...keywords.control import ControlTimestep

        return self._set_control(ControlTimestep, fields, all_cards)

    @staticmethod
    def _format_parameter_value(value: object) -> str:
        """Render ``value`` to the literal text stored in a ``*PARAMETER`` entry."""
        from ...io import formats

        if isinstance(value, bool):
            return str(int(value))
        if isinstance(value, float):
            return formats.fit_float(float(value), formats.eff_width(10))
        return str(value).strip()

    def set_parameter(self, name: str, value: object, ptype: str = "R|I|C",
                     create: bool = True) -> Keyword | None:
        """Set a ``*PARAMETER`` value, updating an existing definition or adding one.

        The first parameter named ``name`` (case-insensitive, across every
        ``*PARAMETER`` / ``*PARAMETER_EXPRESSION`` keyword) has its value replaced;
        if none matches and ``create`` is true, a new literal definition is
        appended to the deck's first ``*PARAMETER`` keyword (creating one if the
        deck has none).

        Parameters
        ----------
        name : str
            Parameter name (without the ``&`` / ``%`` sigil).
        value : object
            The new value. Floats are formatted to fit a 10-column field; ints and
            strings are written as-is.
        ptype : str
            Type flag ``"R"`` (real), ``"I"`` (integer) or ``"C"`` (character).
            Any other value (including the default ``"R|I|C"``) means *infer*: the
            flag is taken from ``value``'s Python type (``int`` -> ``I``,
            ``float`` -> ``R``, else ``C``) when creating, and the existing flag is
            kept when updating.
        create : bool
            When ``name`` is not defined, append a new definition (default) or
            return ``None`` without changing the deck.

        Returns
        -------
        Keyword or None
            The ``*PARAMETER`` / ``*PARAMETER_EXPRESSION`` keyword that was updated
            or created, or ``None`` when ``name`` is undefined and ``create`` is
            false.
        """
        from ...keywords.parameter import ParameterKeyword, _ParameterBase
        from ...params.table import Parameter

        flag = ptype.strip().upper() if isinstance(ptype, str) else ""
        explicit = flag if flag in ("R", "I", "C") else None
        raw = self._format_parameter_value(value)
        key = name.strip().lower()

        for keyword in self.keywords:
            if not isinstance(keyword, _ParameterBase):
                continue
            for entry in keyword.entries:
                if entry.name.lower() == key:
                    entry.raw = raw
                    if explicit is not None:
                        entry.ptype = explicit
                    # A parametrized id (&name) is indexed by the value it resolves
                    # to, and that value just moved.
                    self._graphs_changed()
                    return keyword

        if not create:
            return None

        if explicit is not None:
            new_flag = explicit
        elif isinstance(value, bool) or isinstance(value, int):
            new_flag = "I"
        elif isinstance(value, float):
            new_flag = "R"
        else:
            new_flag = "C"

        keyword = next((kw for kw in self.keywords
                        if isinstance(kw, ParameterKeyword)), None)
        if keyword is None:
            keyword = ParameterKeyword("*PARAMETER", [])
            self.add(keyword)
        keyword.entries.append(
            Parameter(name.strip(), new_flag, raw, is_expression=False))
        self._graphs_changed()
        return keyword

    def set_parameter_expression(self, name: str, expression: str,
                                 ptype: str = "R|I|C") -> Keyword:
        """Set a ``*PARAMETER_EXPRESSION`` entry, updating or adding one.

        The expression counterpart of :meth:`set_parameter`: the value is an
        *expression* (e.g. ``"&HMATOFF + 1230"``), so the entry must live under a
        ``*PARAMETER_EXPRESSION`` keyword, never ``*PARAMETER`` -- mixing the two
        under one ``*PARAMETER`` block is invalid LS-DYNA. If a parameter named
        ``name`` already exists (as an expression) its expression text is
        replaced in place; otherwise a new definition is appended to the deck's
        first ``*PARAMETER_EXPRESSION`` keyword (creating one if the deck has
        none). Returns the ``*PARAMETER_EXPRESSION`` keyword written to.

        ``ptype`` is LS-DYNA's parameter type flag -- ``"R"`` (real), ``"I"``
        (integer) or ``"C"`` (character). Unlike :meth:`set_parameter`, which
        infers it from the Python value's type, an expression is just text and
        carries no type, so an unrecognised ``ptype`` (the default included)
        falls back to ``"I"``. Pass it explicitly for a real-valued expression.
        """
        from ...keywords.parameter import ParameterExpressionKeyword
        from ...params.table import Parameter

        flag = ptype.strip().upper() if isinstance(ptype, str) else ""
        new_flag = flag if flag in ("R", "I", "C") else "I"
        raw = str(expression).strip()
        key = name.strip().lower()

        for keyword in self._by_type.get(ParameterExpressionKeyword, ()):
            for entry in keyword.entries:
                if entry.name.lower() == key:
                    entry.raw = raw
                    if flag in ("R", "I", "C"):
                        entry.ptype = flag
                    self._graphs_changed()
                    return keyword

        keyword = next(iter(self._by_type.get(ParameterExpressionKeyword, ())), None)
        if keyword is None:
            keyword = ParameterExpressionKeyword("*PARAMETER_EXPRESSION", [])
            self.add(keyword)
        keyword.entries.append(
            Parameter(name.strip(), new_flag, raw, is_expression=True))
        self._graphs_changed()
        return keyword

    def get_parameters(self) -> dict[str, object]:
        """All ``*PARAMETER`` definitions as a ``{name: Parameter}`` mapping.

        Only literal ``*PARAMETER`` entries are returned; use
        :meth:`get_parameter_expression` for ``*PARAMETER_EXPRESSION`` and
        ``deck.parameters`` for a resolving table over both.
        """
        from ...keywords.parameter import ParameterKeyword

        return {entry.name: entry
                for keyword in self._by_type.get(ParameterKeyword, ())
                for entry in keyword.entries}

    def get_parameter_expression(self) -> dict[str, object]:
        """All ``*PARAMETER_EXPRESSION`` definitions as a ``{name: Parameter}`` map."""
        from ...keywords.parameter import ParameterExpressionKeyword

        return {entry.name: entry
                for keyword in self._by_type.get(ParameterExpressionKeyword, ())
                for entry in keyword.entries}
