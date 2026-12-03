"""The cards and fields a keyword class declares (for matching them to the manual)."""

from __future__ import annotations


def _walk(thing, out: list, seen: set) -> None:
    from ..core.card import Card

    if isinstance(thing, Card):
        if id(thing) not in seen:
            seen.add(id(thing))
            out.append(thing)
    elif isinstance(thing, (list, tuple)):
        for item in thing:
            _walk(item, out, seen)
    elif isinstance(thing, dict):
        for item in thing.values():
            _walk(item, out, seen)
    elif isinstance(getattr(thing, "cards", None), list):      # a material layout rule
        _walk(thing.cards, out, seen)


def cards_of(cls) -> list:
    """Every :class:`~HBMToolbox.DynaParser.core.card.Card` ``cls`` declares, in any option."""
    return [card for card, _ in cards_with_kind(cls)]


def cards_with_kind(cls) -> list:
    """``(card, kind)`` for every card of ``cls``; ``kind`` says when the class reads it.

    ``"always"`` (a required card, or an optional tail), ``"option"`` (only when
    the keyword name carries an option) or ``"value"`` (only when earlier values
    call for it). Only materials state this; for any other class every card is
    ``"always"`` -- which it need not be, so the manual's own Card Summary decides
    there.
    """
    rules = getattr(cls, "_rules", None)
    if callable(rules):
        from ..keywords.mat import AnyOption, Option, OptTail, Req
        pairs = []
        for rule in rules():
            if isinstance(rule, Req):
                kind = "always"
            elif isinstance(rule, OptTail):
                kind = "always" if rule.when is None else "value"
            elif isinstance(rule, (Option, AnyOption)):
                kind = "option"
            else:
                kind = "value"
            pairs.extend((card, kind) for card in rule.cards)
        return pairs
    found: list = []
    seen: set = set()
    for klass in cls.__mro__:
        for name, value in vars(klass).items():
            if not name.startswith("__"):
                _walk(value, found, seen)
    return [(card, "always") for card in found]


def real_fields(card) -> list:
    """The fields of ``card`` the manual names: not the gaps (``reserved``, ``unused*``)."""
    return [f for f in card.fields
            if not f.reserved and not f.name.lower().startswith("unused")]
