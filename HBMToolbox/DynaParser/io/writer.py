"""Write a :class:`~HBMToolbox.DynaParser.model.deck.Deck` back to LS-DYNA keyword text.

Keywords are emitted in the canonical export order (planning.txt section 6).
The sort is stable, so keywords of the same type keep their insertion order.

Two export modes:

* **flat** (the default :meth:`Deck.write`): every data keyword inlined into one
  file in canonical order; ``*INCLUDE`` markers are dropped.
* **structured**: each :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` written to its
  own file, preserving the ``*INCLUDE`` references between them.
"""

from __future__ import annotations

import contextlib
import copy
import os
import secrets
import shutil
from contextvars import ContextVar
from pathlib import Path

from ..core.field import ParameterRef
from ..core.generic import GenericKeyword
from ..core.registry import export_rank
from ..io import formats
from ..model.deck import Deck
from ..model.includes import IncludeFile

#: A single rank the whole ``*MAT_*`` block collapses to, so materials sort among
#: themselves by id rather than by type (see :func:`_sort_key`). It is the rank of
#: the first material entry, so the block still sits where it does in the canonical
#: order (after ``*DAMPING_*``, before ``*EOS_*`` / ``*SECTION_*``).
_MAT_RANK = export_rank("*MAT_ADD_EROSION")


#: How a ``&parameter`` material id is resolved while a deck is written
#: (``ParameterRef -> value``), or None: set by :func:`_resolving` around a
#: write, so a parametrized MID sorts by its value like any other id.
_RESOLVE: ContextVar = ContextVar("writer_resolve", default=None)


@contextlib.contextmanager
def _resolving(deck):
    """Resolve ``&parameter`` material ids against ``deck`` for the duration."""
    token = _RESOLVE.set(getattr(deck, "resolve", None))
    try:
        yield
    finally:
        _RESOLVE.reset(token)


def _material_key(value) -> int | str | None:
    """What a MID value names a material by: its integer, also that of a
    ``&parameter`` the deck resolves; else the reference by its name (``"&HM1"``)
    -- a material and its ``*MAT_ADD_*`` cards written with the same reference
    belong together even unresolved. ``None``: blank or not an id."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, ParameterRef):
        resolve = _RESOLVE.get()
        if resolve is not None:
            try:
                resolved = resolve(value)
            except (KeyError, ValueError, ArithmeticError, TypeError):
                resolved = None
            if isinstance(resolved, float) and resolved.is_integer():
                resolved = int(resolved)
            if isinstance(resolved, int) and not isinstance(resolved, bool):
                return resolved
        return "&" + value.name
    return None


def _mid(keyword) -> int | str | None:
    """The material key (:func:`_material_key`) of a keyword's MID."""
    return _material_key(getattr(keyword, "mid", None))


def _sort_key(keyword) -> tuple:
    """Canonical export-order key.

    Non-material keywords sort by their :func:`export_rank`. Materials instead
    sort **by id, numerically, regardless of type** (``*MAT_*`` id 1, then id 2,
    ...); a ``*MAT_ADD_EROSION`` / ``*MAT_ADD_DAMAGE_GISSMO`` shares the id of the
    material it extends and, via the trailing flag, is emitted directly after it.
    A ``&parameter`` id sorts by its value where the deck defines it, else after
    the numbered materials by its name -- with the ``*MAT_ADD_*`` cards naming the
    same parameter right after it. An id-less material (blank) sorts to the end of
    the block, keeping its insertion order (the sort is stable).
    """
    name = keyword.name.upper()
    if name.startswith("*MAT_"):
        mid = _mid(keyword)
        add = 1 if name.startswith("*MAT_ADD_") else 0
        if isinstance(mid, int):
            return (_MAT_RANK, 0, mid, "", add)
        if isinstance(mid, str):
            return (_MAT_RANK, 1, 0, mid, add)
        return (_MAT_RANK, 2, 0, "", add)
    return (export_rank(name), -1, 0, "", 0)


def _ordered(keywords: list) -> list:
    """Return keywords in canonical export order (stable sort)."""
    return sorted(keywords, key=_sort_key)


#: Cross-section-set card fields that name a set, mapped to that set's entity
#: (``nsid`` -> a ``*SET_NODE``, ``hsid`` -> a ``*SET_SOLID``, ...).
_XSEC_SET_FIELDS = {"nsid": "NODE", "hsid": "SOLID", "bsid": "BEAM",
                    "ssid": "SHELL", "tsid": "TSHELL", "dsid": "DISCRETE"}


def _set_entity(name: str) -> str | None:
    """Entity of a ``*SET_<ENTITY>_...`` keyword (``"NODE"``, ``"SHELL"``, ...)."""
    parts = name.upper().split("_")
    return parts[1] if len(parts) >= 2 and parts[0] == "*SET" else None


def _positive_int(value) -> int | None:
    """``value`` as a positive int, or None (skips 0 and *PARAMETER refs)."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _referenced_sets(keyword) -> list[tuple[str, int]]:
    """``(entity, sid)`` set references a referrer card holds, in card order.

    Handles ``*DATABASE_HISTORY_<ENTITY>_SET`` and ``_SET_LOCAL`` (their bodies
    list set ids of that one entity) and ``*DATABASE_CROSS_SECTION_SET`` / ``_ID``
    (its fields name sets of several entities). Every other keyword references
    nothing.
    """
    name = keyword.name.upper()
    refs: list[tuple[str, int]] = []
    if name.startswith("*DATABASE_HISTORY_"):
        # ``_SET`` lists its set ids as the whole body; ``_SET_LOCAL`` carries
        # each one as the first field of a (sid, cid, ref, hfo) record instead.
        option = name[len("*DATABASE_HISTORY_"):]
        if option.endswith("_SET"):
            entity = option[:-len("_SET")]
            sids = getattr(keyword, "ids", ())
        elif option.endswith("_SET_LOCAL"):
            entity = option[:-len("_SET_LOCAL")]
            sids = [record[0] for record in getattr(keyword, "entries", ())]
        else:
            return refs
        for sid in sids:
            got = _positive_int(sid)
            if got is not None:
                refs.append((entity, got))
    elif name.startswith("*DATABASE_CROSS_SECTION_SET"):
        values = getattr(keyword, "values", {})
        for field, entity in _XSEC_SET_FIELDS.items():
            got = _positive_int(values.get(field, 0))
            if got is not None:
                refs.append((entity, got))
    return refs


def _colocate_referenced_sets(ordered: list) -> list:
    """Relocate each set a ``*DATABASE_HISTORY_*_SET`` / ``*DATABASE_CROSS_SECTION_SET``
    card references to sit directly under that card.

    A set may be defined only once, so each referenced set is moved under the
    *first* referrer (in export order) that names it; any later referrers keep
    only the id reference. Sets absent from ``ordered`` -- e.g. defined in a
    different include file during structured export -- are left where they are.
    """
    set_index: dict[tuple[str, int], object] = {}
    for kw in ordered:
        entity = _set_entity(kw.name)
        if entity is None:
            continue
        sid = _positive_int(getattr(kw, "sid", None))
        if sid is not None:
            set_index.setdefault((entity, sid), kw)
    if not set_index:
        return ordered

    follow: dict[int, list] = {}     # id(referrer) -> [set kw, ...] to emit after it
    claimed: set[int] = set()        # id() of every relocated set keyword
    for kw in ordered:
        for ref in _referenced_sets(kw):
            target = set_index.get(ref)
            if target is not None and id(target) not in claimed:
                claimed.add(id(target))
                follow.setdefault(id(kw), []).append(target)
    if not claimed:
        return ordered

    out: list = []
    for kw in ordered:
        if id(kw) in claimed:
            continue                 # emitted under its referrer instead
        out.append(kw)
        out.extend(follow.get(id(kw), ()))
    return out


def _colocate_framed_blocks(ordered: list) -> list:
    """Emit every keyword a framing block holds between its two markers.

    A ``*HASH`` block is what LS-DYNA checksums, a ``*VENDOR_BEGIN`` block what a
    vendor's license key is good for (:mod:`~..core.framing`): what such a block
    frames *is* the block. Writing its members out into their own export slots
    would leave the two markers standing around nothing and scatter the contents
    through the file -- a deck that, for a hash, still solves and has quietly
    dissolved the one thing the block exists to state, and that for a vendor
    block no longer runs at all. They are relocated here the way a referenced
    set is relocated under the card that names it: the canonical order is the
    default, not a rule that outranks what a keyword says about its neighbours.

    A block may stand in a block of another kind (a hashed vendor block); it is
    written where it stands in the outer one, with its own members inside it.

    Members absent from ``ordered`` -- another include file's, on the per-file
    path, or one a caller removed from the deck -- are left alone. This places
    keywords; it does not resurrect them.
    """
    from ..core.framing import FramingKeyword

    blocks = [kw for kw in ordered if isinstance(kw, FramingKeyword) and kw.members]
    if not blocks:
        return ordered
    present = {id(kw) for kw in ordered}
    follow: dict[int, list] = {}     # id(head) -> [member, ..., end]
    claimed: set[int] = set()
    for block in blocks:
        inside = [kw for kw in block.members if id(kw) in present and kw is not block]
        end = block.end
        if end is not None and id(end) in present:
            inside.append(end)
        claimed.update(id(kw) for kw in inside)
        follow[id(block)] = inside
    if not claimed:
        return ordered

    out: list = []
    emitted: set[int] = set()

    def emit(kw) -> None:
        # Depth first, so a nested block's members land inside it; ``emitted``
        # keeps a keyword two blocks claim to the first (the innermost, as a
        # nested block is reached before the outer block's later members).
        if id(kw) in emitted:
            return
        emitted.add(id(kw))
        out.append(kw)
        for member in follow.get(id(kw), ()):
            emit(member)

    for kw in ordered:
        if id(kw) not in claimed:
            emit(kw)
    for kw in ordered:               # claimed by blocks that are themselves cut off
        emit(kw)
    return out


def _dedupe_markers(keywords: list) -> list:
    """Keep at most one ``*KEYWORD`` and one ``*END``.

    Merging several files into one output (e.g. flattening a deck whose include
    files each carried their own markers) otherwise yields a run of ``*KEYWORD``
    lines at the top and ``*END`` lines at the bottom. The first occurrence is
    kept (the master's ``*KEYWORD``, preserving its ``LONG=`` option).
    """
    seen = set()
    out = []
    for kw in keywords:
        name = kw.name.upper()
        if name in ("*KEYWORD", "*END"):
            if name in seen:
                continue
            seen.add(name)
        out.append(kw)
    return out


# Section banner comments (opt-in via section_comments=True). Each keyword maps
# to a coarse section; a banner is emitted when the section changes. Order does
# not matter (matched by prefix); markers (*KEYWORD/*END/*TITLE) get no banner.
_SECTIONS: list[tuple[str, str]] = [
    ("*PARAMETER", "parameters"),
    ("*INCLUDE", "includes"),
    ("*CONTROL_", "control"),
    ("*DAMPING_", "damping"),
    ("*DATABASE_", "database"),
    ("*MAT_", "materials"),
    ("*SECTION_", "sections"),
    ("*HOURGLASS", "sections"),
    ("*PART", "parts"),
    ("*NODE", "nodes"),
    ("*ELEMENT_", "elements"),
    ("*SET_", "sets"),
    ("*DEFINE_", "defines"),
    ("*CONSTRAINED_", "constraints"),
    ("*CONTACT", "contact"),
    ("*SENSOR", "sensors"),
]

_BANNER_RULE = "$" + "*" * 70


def _section_of(name: str) -> str | None:
    """Coarse section title for a keyword name, or None (no banner)."""
    upper = name.upper()
    if upper in ("*KEYWORD", "*END", "*TITLE"):
        return None
    for prefix, title in _SECTIONS:
        if upper.startswith(prefix):
            return title
    return None


def _banner(title: str) -> list[str]:
    """A ``$`` comment banner introducing a section.

    An empty ``$`` comment line precedes and follows the banner so the sections
    stand out from the surrounding keywords.
    """
    return ["$", _BANNER_RULE, f"$ {title}", _BANNER_RULE, "$"]


def _unframer(frame):
    """A ``kw -> kw`` undoing ``frame``'s id offsets on a *copy*, or ``None``.

    An ``*INCLUDE_TRANSFORM``'s IDNOFF/IDEOFF/... were applied when the file was
    read, so the deck holds the ids the assembled model has; the file itself
    holds the ids it was written with, and gets them back here. ``None`` when the
    file sits in no frame or its frame offsets nothing -- the overwhelming
    majority of files, which are then rendered untouched.

    On a copy, and not by shifting the keyword and shifting it back, because a
    save runs on a worker thread while the model is on screen: a deck whose ids
    are briefly wrong is a viewer briefly drawing the wrong thing, and a save
    that fails halfway leaves them wrong for good. The copy costs one keyword's
    memory at a time and nothing at all for a file with no offsets.
    """
    from ..keywords.include import offset_groups
    from ..model.ids import offset, remap_ids

    groups = [] if frame is None else offset_groups(frame.offsets, sign=-1)
    if not groups:
        return None

    def unframed(keyword):
        # An ``*INCLUDE`` marker's ``child`` is a link into the file tree, not
        # data of its own -- and the file it names holds every keyword below it.
        # Seeded into the memo (the way ``Keyword.__deepcopy__`` seeds the
        # ``source_include`` back-reference) so copying one marker does not copy
        # the entire subtree hanging off it.
        memo = {}
        child = getattr(keyword, "child", None)
        if child is not None:
            memo[id(child)] = child
        clone = copy.deepcopy(keyword, memo)
        for delta, kinds in groups:
            remap_ids([clone], offset(delta), kinds=kinds)
        return clone

    return unframed


def _render(keywords: list, preamble: list[str] | None = None,
            section_comments: bool = False, restore_original: bool = False,
            separators: bool = False, frame=None,
            include_paths: dict[int, str] | None = None,
            raw: tuple[dict[int, list], list] | None = None) -> str:
    # ``raw`` is what :func:`_place_raw` made of the verbatim blocks that are not
    # in ``keywords``: those that follow a keyword, and those after the ``*END``.
    # ``restore_original`` selects per-file (structured) serialisation, where an
    # *INCLUDE_TRANSFORM child's *NODE blocks re-emit their untransformed coords
    # and ``frame`` -- the file's own -- takes its id offsets back off again.
    emit = (lambda kw: kw.write_original()) if restore_original else (lambda kw: kw.write())
    unframe = _unframer(frame)

    def bulk(kw) -> str | None:
        """A bulk keyword's cards as one string, or ``None`` to render them singly.

        Millions of one-line Python strings that only ever get joined below cost
        more than formatting them does -- and they are built with the GIL held,
        which is what stalled the viewer while a save ran on a worker thread.

        Only a block whose cards come from its own table can take it: on the
        per-file path an ``*INCLUDE_TRANSFORM`` child's nodes are re-emitted from
        their untransformed source, so those are rendered line by line as before.
        """
        hook = getattr(kw, "write_body_text", None)
        if hook is None:
            return None
        if restore_original and kw.write_original_differs():
            return None
        return hook()

    deck_format = formats.active_mode()

    def own_format(kw):
        """The format context *kw* is written in, and its keyword-line suffix.

        A keyword read in a format other than the deck's (``format_mode``) is
        written back in it, suffix and widths, or a value that only fits that
        format -- a nine-digit id from ``*NODE %`` -- has nowhere to go.
        """
        mode = getattr(kw, "format_mode", None)
        if mode is None or mode == deck_format:
            return contextlib.nullcontext(), ""
        return formats.format_mode(mode), " " + formats.MODE_SUFFIXES[mode]

    lines: list[str] = list(preamble or [])
    # Framed blocks last: a keyword both passes want belongs to the block, whose
    # markers mean nothing without it, rather than under the card that names it.
    ordered = _colocate_framed_blocks(
        _colocate_referenced_sets(_ordered(_dedupe_markers(keywords))))
    if raw is not None:
        ordered = _insert_raw(ordered, *raw)
    # what a *HASH / *VENDOR_BEGIN block frames is written as it is: no material
    # separator inside one (a hash covers its lines)
    from ..core.framing import FramingKeyword
    framed = {id(member) for kw in ordered if isinstance(kw, FramingKeyword)
              for member in kw.members}
    current_section = None
    i = 0
    while i < len(ordered):
        keyword = ordered[i]
        if section_comments:
            section = _section_of(keyword.name)
            if section is not None and section != current_section:
                lines.extend(_banner(section))
                current_section = section
        if unframe is not None:
            keyword = unframe(keyword)
        child = getattr(keyword, "child", None)
        if include_paths is not None and id(child) in include_paths:
            # Relocate only the emitted marker. Its child and source_include
            # belong to the live deck and must neither be copied nor renamed.
            keyword = copy.deepcopy(keyword, {id(child): child})
            keyword.set_path(include_paths[id(child)])
        context, suffix = own_format(keyword)
        with context:
            body = bulk(keyword)
            block = [keyword.name, body] if body else emit(keyword)
            i += 1
            # Merge consecutive same-name groupable keywords under one keyword
            # line (e.g. several *SECTION_SHELL definitions written as one
            # block) -- only where they are in the same format, which is what
            # the one keyword line they share says they are -- and in the same
            # card layout (``layout_key``), which the reader decides per block.
            # Not across a blank card, though: the reader skips blank lines,
            # so a definition with one (a *SECTION_SHELL without its thickness
            # card) would hand its next card to the one after it -- that one
            # keeps a keyword line of its own.
            if keyword.GROUPABLE and not _has_blank_card(block[1:]):
                while i < len(ordered) and ordered[i].GROUPABLE \
                        and ordered[i].name == keyword.name \
                        and getattr(ordered[i], "format_mode", None) \
                        == getattr(keyword, "format_mode", None) \
                        and ordered[i].layout_key == keyword.layout_key:
                    nxt = ordered[i] if unframe is None else unframe(ordered[i])
                    more = bulk(nxt)
                    body = [more] if more else emit(nxt)[1:]
                    if _has_blank_card(body):
                        break
                    block.extend(body)
                    i += 1
        if suffix and block:
            block[0] = block[0] + suffix
        lines.extend(block)
        # A ``$`` comment line after each keyword block (except the last) makes
        # the written file easier to scan. Opt-in so faithful round-trips stay so.
        # A material always gets one, after the ``*MAT_ADD_*`` cards extending
        # it (:func:`_ends_material`), unless a framing block holds it. The
        # reader drops comment lines, but a block kept verbatim keeps its own,
        # so one ending in a bare ``$`` gets none more: a file written again
        # comes out the same.
        if ((separators and i < len(ordered))
                or (id(ordered[i - 1]) not in framed and _ends_material(keyword, ordered, i))) \
                and not (lines and lines[-1].strip() == "$"):
            lines.append("$")
    text = "\n".join(lines)
    return text + "\n" if text else text


def _ends_material(keyword, ordered: list, i: int) -> bool:
    """Whether ``keyword`` closes a material's group: it is a ``*MAT_`` card
    (the material, or a ``*MAT_ADD_*`` extending it) and ``ordered[i]`` -- the
    next block -- is no ``*MAT_ADD_*`` of the same material."""
    if not keyword.name.upper().startswith("*MAT_"):
        return False
    if i >= len(ordered):
        return True
    nxt = ordered[i]
    if not nxt.name.upper().startswith("*MAT_ADD_"):
        return True
    mid, nxt_mid = _any_mid(keyword), _any_mid(nxt)
    return mid is None or nxt_mid != mid


def _any_mid(keyword) -> int | str | None:
    """The MID of a material card, read or kept verbatim."""
    mid = _mid(keyword)
    if mid is None and isinstance(keyword, GenericKeyword):
        mid = _raw_mid(keyword)
    return mid


def _has_blank_card(body) -> bool:
    """Whether written keyword lines hold an empty card (a blank line)."""
    return any(not line.strip() for part in body for line in str(part).split("\n"))


def _raw_mid(kw) -> int | str | None:
    """The material key (:func:`_material_key`) of a verbatim ``*MAT_ADD_*``
    block: the first field of its first card (after the title line of a
    ``_TITLE`` option), or ``None`` (blank, a body that does not start that way)."""
    lines = [line for line in getattr(kw, "body_lines", ()) if not line.startswith("$")]
    if kw.name.upper().endswith("_TITLE"):
        lines = lines[1:]
    if not lines:
        return None
    line = formats.strip_comment(lines[0])
    if formats.is_free_format(line):
        field = line.split(",", 1)[0]
    else:
        field = line[:20 if getattr(kw, "read_mode", None) == "long" else 10]
    token = field.strip()
    core = token[1:] if token[:1] in "+-" else token
    if core.startswith("&"):
        return _material_key(ParameterRef(name=core[1:], raw=token))
    try:
        return int(token)
    except ValueError:
        return None


def _material_anchors(keywords: list) -> dict[int | str, object]:
    """``mid -> keyword`` a verbatim ``*MAT_ADD_*`` block of that material is
    written after: the last of the material's cards in export order -- the
    material itself, or the last ``*MAT_ADD_*`` card already extending it."""
    last: dict[int | str, tuple] = {}
    for position, kw in enumerate(keywords):
        if not kw.name.upper().startswith("*MAT_"):
            continue
        mid = _mid(kw)
        if mid is not None:
            key = (_sort_key(kw), position)
            if mid not in last or key > last[mid][0]:
                last[mid] = (key, kw)
    return {mid: kw for mid, (_, kw) in last.items()}


def _place_raw(keywords: list, raw) -> tuple[list, tuple[dict[int, list], list] | None]:
    """Sort verbatim blocks into where :func:`_render` puts them.

    ``(keywords, placement)``: a block read after its file's ``*END`` goes to the
    tail of the output (in the order read); a ``*MAT_ADD_*`` block -- an
    extension of a material card -- goes right after its material (and the
    extensions of it the reader knows), if that material is in ``keywords``;
    any other one that followed a keyword goes right after it -- if that keyword
    is in ``keywords`` -- keyed by its id, and after the whole group when that
    keyword is a material or one of its extensions; one whose keyword is gone, or that
    came first in its file, is added to ``keywords`` and sorts where an unknown
    name ranks, just before ``*END``.
    """
    raw = list(raw)
    if not raw:
        return keywords, None
    # the ones a repeated *KEYWORD / *END is dropped for are not written
    present = {id(kw) for kw in _dedupe_markers(keywords)}
    anchored: dict[int, list] = {}
    loose: list = []
    tail: list = []
    materials: dict[int | str, object] | None = None
    for kw in raw:
        anchor = getattr(kw, "anchor", None)
        mid = None
        if getattr(kw, "after_end", False):
            pass
        else:
            if materials is None and (kw.name.upper().startswith("*MAT_")
                                      or getattr(anchor, "name", "").upper().startswith("*MAT_")):
                materials = _material_anchors(keywords)
            if kw.name.upper().startswith("*MAT_ADD_"):
                mid = _raw_mid(kw)          # an extension goes to its own material
            if (mid is None or mid not in materials) and anchor is not None \
                    and anchor.name.upper().startswith("*MAT_"):
                mid = _mid(anchor)          # else behind the whole group it followed
            if mid is not None:
                anchor = materials.get(mid, anchor)
        if getattr(kw, "after_end", False):
            tail.append(kw)
        elif anchor is not None and id(anchor) in present:
            anchored.setdefault(id(anchor), []).append(kw)
        else:
            loose.append(kw)
    if loose:
        keywords = [*keywords, *loose]
    return keywords, (anchored, tail) if anchored or tail else None


def _insert_raw(ordered: list, anchored: dict[int, list], tail: list) -> list:
    """*ordered* with the verbatim blocks put in: each after its anchor, the
    ones read past an ``*END`` last, behind an ``*END`` of their own if the
    output has none (written bare they would be input)."""
    out: list = []
    for kw in ordered:
        out.append(kw)
        out.extend(anchored.get(id(kw), ()))
    if tail:
        if not any(kw.name.upper() == "*END" for kw in out):
            out.append(GenericKeyword.from_block("*END", "*END", []))
        out.extend(tail)
    return out


def _with_raw(keywords: list, deck: Deck, keep_unsupported: bool,
              include_file: IncludeFile | None = None):
    """``(keywords, placement)``: *keywords* and where the deck's verbatim-kept
    ones go (:func:`_place_raw`), if they are wanted.

    Those are the keywords the reader has no class for, and the ones a partial
    read left out; both are written back exactly as they were read. *include_file*
    narrows them to the ones read from that file, for a per-file export.
    """
    if not keep_unsupported or not deck.unsupported:
        return keywords, None
    return _place_raw(keywords, (kw for kw in deck.unsupported
                                 if include_file is None or kw.source_include is include_file))


def write_string(deck: Deck, section_comments: bool = False,
                 separators: bool = False, keep_unsupported: bool = True) -> str:
    """Serialise a deck to a single (flat) string, ending with one newline.

    Keywords this reader does not support are written back verbatim, each after
    the keyword it followed in its file, or just before ``*END`` when that one
    is gone; a block that stood after an ``*END`` is written after the single
    ``*END`` (:attr:`Deck.unsupported`). ``keep_unsupported=False``
    leaves them out, which is what every export did before -- a model read and
    written again lost them without a word.

    Parameters
    ----------
    section_comments : bool
        If True, emit a ``$`` comment banner before each keyword section
        (parts, nodes, elements, ...). Off by default so round-trip output
        stays byte-faithful.
    separators : bool
        If True, emit a ``$`` comment line after each keyword block for
        readability. Off by default so round-trip output stays byte-faithful.

    Examples
    --------
    >>> from HBMToolbox.DynaParser.io.reader import read_string
    >>> text = "*KEYWORD\\n*END\\n"
    >>> write_string(read_string(text)) == text
    True
    """
    with formats.format_mode(formats.deck_mode(deck.long, deck.i10)), _resolving(deck):
        keywords, raw = _with_raw(deck.keywords, deck, keep_unsupported)
        return _render(keywords, deck.preamble, section_comments,
                       separators=separators, raw=raw)


def _stage(path: Path, text: str) -> Path:
    """Write ``text`` completely to a temporary file beside ``path``; return it.

    Same directory, so the later :func:`os.replace` stays on one file system and
    is atomic. The file is created with mode 0o666 under the process umask, as
    ``open`` would, and takes the mode of a ``path`` that exists -- without
    touching the umask, which other threads (a window's) share. A failure removes
    the temporary file and leaves ``path`` as it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            break
        except FileExistsError:
            continue
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copymode(path, tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _landing(path: str | os.PathLike[str]) -> Path:
    """Where a write to ``path`` lands: through a symbolic link, as
    ``write_text`` did -- replacing the link itself by a file would cut the
    deck it points to off from what was written."""
    path = Path(path)
    return path.resolve() if path.is_symlink() else path


def _commit(staged: list[tuple[Path, Path]]) -> None:
    """Replace each target by its staged file; on failure drop what is left staged.

    Every file was written completely before the first replace, so what can still
    fail here is the rename itself.
    """
    done = 0
    try:
        for tmp, target in staged:
            os.replace(tmp, target)
            done += 1
    except BaseException:
        for tmp, _target in staged[done:]:
            tmp.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: str | os.PathLike[str], text: str) -> None:
    """``Path(path).write_text`` that cannot leave ``path`` truncated."""
    target = _landing(path)
    _commit([(_stage(target, text), target)])


def write(deck: Deck, path: str | os.PathLike[str],
          section_comments: bool = False, separators: bool = False,
          keep_unsupported: bool = True) -> None:
    """Write a deck to ``path`` flat (includes inlined) in canonical order.

    Unsupported keywords are kept, verbatim; see :func:`write_string`.
    """
    _write_text_atomic(
        path, write_string(deck, section_comments, separators, keep_unsupported))


# flat export is the same as the default; named for symmetry with structured.
write_flat = write


def export_include(include_file: IncludeFile, path: str | os.PathLike[str],
                   separators: bool = False, long: bool = False,
                   mode: str | None = None, unsupported=()) -> None:
    """Write the keywords of a single include file to ``path`` in canonical order.

    *mode* is the deck's input format (:func:`formats.deck_mode`), exactly as
    :func:`write_string` / :func:`write_structured` take it from the deck.
    It is not optional bookkeeping: an include of a ``*KEYWORD LONG=`` deck
    written at the default widths is a file LS-DYNA reads back wrong, so
    :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_include` passes the
    deck's own through. ``long=True`` is the older spelling of ``mode="long"``.

    *unsupported* are the verbatim-kept keywords read from this file, written
    back with it (an include file does not know its deck, so the caller --
    :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_include` -- passes them).
    """
    if mode is None:
        mode = "long" if long else "standard"
    with formats.format_mode(mode):
        keywords, raw = _place_raw(list(include_file.keywords), unsupported)
        text = _render(keywords, include_file.preamble,
                       restore_original=True, separators=separators,
                       frame=include_file.frame, raw=raw)
    _write_text_atomic(path, text)


def _target_path(out_dir: Path, filename: str, claimed: set[Path]) -> Path:
    """Where a structured export writes the include file called ``filename``.

    Always *inside* ``out_dir``. An ``*INCLUDE`` path may be absolute, or reach
    upwards with ``..``; joining either onto ``out_dir`` puts the output somewhere
    else entirely -- an absolute one straight back over the source file the deck
    was read from, which turns "export a modified model to a new directory" into
    "overwrite the original". Such a path is flattened to its bare file name.

    Two flattened names can then collide where the original paths did not, so a
    name already in ``claimed`` gets a numeric suffix rather than overwriting the
    file written under it. ``claimed`` is updated with the returned path.

    Examples
    --------
    >>> claimed = set()
    >>> _target_path(Path("/out"), "parts/skull.k", claimed).as_posix()
    '/out/parts/skull.k'
    >>> _target_path(Path("/out"), "/models/thums/skull.k", claimed).as_posix()
    '/out/skull.k'
    >>> _target_path(Path("/out"), "../skull.k", claimed).as_posix()
    '/out/skull_2.k'
    """
    candidate = Path(filename)
    if candidate.is_absolute() or ".." in candidate.parts:
        candidate = Path(candidate.name)
    target = out_dir / candidate
    if target in claimed:
        stem, suffix = target.stem, target.suffix
        index = 2
        while target in claimed:
            target = target.with_name(f"{stem}_{index}{suffix}")
            index += 1
    claimed.add(target)
    return target


def structured_paths(includes, out_dir: str | os.PathLike[str]
                     ) -> list[tuple[IncludeFile, Path]]:
    """The export plan of :func:`write_structured`: where each include file of
    ``includes`` (an :class:`IncludeTree`, or any iterable of
    :class:`IncludeFile`) would be written below ``out_dir``, in tree order.

    The one place the paths are decided -- an absolute or upward include path
    flattened to its bare name, a name already taken given a ``_2``, ``_3``
    suffix (:func:`_target_path`) -- so a preview or an "overwrite?" check lists
    exactly the files the writer will replace. Touches nothing on disk.
    """
    out_dir = Path(out_dir)
    claimed: set[Path] = set()
    return [(inc, _target_path(out_dir, inc.filename, claimed)) for inc in includes]


def _home_strays(deck: Deck) -> None:
    """Put every keyword that no include file lists into one.

    Into the file it names as its source, when that file is part of the tree
    -- a copy of a card then stands beside the original -- and otherwise into
    the master file. Mutates the deck's include lists (as
    :meth:`~HBMToolbox.DynaParser.model.deck.Deck.move` does); a keyword that
    already belongs somewhere is not touched.
    """
    files = {id(f) for f in deck.includes}
    master = deck.includes.master
    for kw in deck.keywords:
        home = getattr(kw, "source_include", None)
        if home is not None and id(home) in files and home.contains(kw):
            continue
        deck.move(kw, home if home is not None and id(home) in files else master)


def write_structured(deck: Deck, out_dir: str | os.PathLike[str],
                     separators: bool = False,
                     keep_unsupported: bool = True) -> list[tuple[IncludeFile, Path]]:
    """Write every include file to ``out_dir``, preserving the include structure.

    Returns each include file with the path it was written to.

    Each :class:`IncludeFile` is written under its ``filename`` (the master's
    preamble is emitted with the master file). ``*INCLUDE`` references are made
    relative to their exported parent, without changing the live deck.

    Every file lands inside ``out_dir``: an absolute or upward (``..``) include
    path is flattened to its bare name (see :func:`_target_path`), so exporting a
    deck read from absolute includes cannot write back over its own source.

    A keyword added to the deck after reading (``deck.add``, ``deck.add_part``,
    a :func:`copy.deepcopy` of a card) is in no file's list yet; it is placed
    first (:func:`_home_strays`), or the structured output would silently lack it.
    """
    if deck.includes is None:
        raise ValueError("deck has no include tree")
    _home_strays(deck)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {id(inc): path for inc, path in structured_paths(deck.includes, out_dir)}
    # Every file must land inside out_dir. A directory there that is a symbolic
    # link (out/sub -> the source's include directory) would otherwise carry the
    # write over the source files, so the landing is resolved before anything is
    # staged. (_landing's own link-following is meant for write_in_place.)
    root = out_dir.resolve()
    landings: dict[int, Path] = {}
    for inc in deck.includes:
        landing = _landing(targets[id(inc)]).resolve()
        if not landing.is_relative_to(root):
            raise ValueError(f"{targets[id(inc)]} leads outside {out_dir} "
                             f"(through a symbolic link, to {landing}); nothing written")
        landings[id(inc)] = landing
    # Each file is staged right after it is rendered and none is put in place before
    # all are, so a failure while rendering or writing leaves the previous export
    # untouched -- without keeping every rendered text in memory at once.
    staged: list[tuple[Path, Path]] = []
    try:
        with formats.format_mode(formats.deck_mode(deck.long, deck.i10)), _resolving(deck):
            for include_file in deck.includes:
                preamble = (deck.preamble if include_file.is_master
                            else include_file.preamble)
                target = targets[id(include_file)]
                include_paths = {
                    id(kw.child): Path(os.path.relpath(targets[id(kw.child)],
                                                      target.parent)).as_posix()
                    for kw in include_file.keywords
                    if id(getattr(kw, "child", None)) in targets
                }
                keywords, raw = _with_raw(include_file.keywords, deck,
                                          keep_unsupported, include_file)
                text = _render(
                    keywords, preamble, restore_original=True,
                    separators=separators, frame=include_file.frame,
                    include_paths=include_paths, raw=raw)
                landing = landings[id(include_file)]
                staged.append((_stage(landing, text), landing))
    except BaseException:
        for tmp, _target in staged:
            tmp.unlink(missing_ok=True)
        raise
    _commit(staged)
    return [(inc, targets[id(inc)]) for inc in deck.includes]


def in_place_path(deck: Deck, include_file: IncludeFile) -> Path | None:
    """Where :func:`write_in_place` writes ``include_file``: the file it was read
    from, or -- for one made since, which has never been on disk -- its
    ``*INCLUDE`` name taken from the master's directory (an absolute name as it
    is). ``None`` when there is neither: a deck built in memory, or a file whose
    master has no place on disk."""
    if include_file.resolved is not None:
        return Path(include_file.resolved)
    name = Path(include_file.filename)
    if name.is_absolute():
        return name
    master = deck.includes.master if deck.includes is not None else None
    if master is None or master.resolved is None:
        return None
    return Path(master.resolved).parent / name


def write_in_place(deck: Deck, includes=None, separators: bool = False,
                   keep_unsupported: bool = True) -> list[tuple[IncludeFile, Path]]:
    """Write include files back over the files they were read from.

    ``includes`` are the :class:`IncludeFile` objects to write (default: every one);
    each goes to :func:`in_place_path`, and one made since the read is given
    that path as its ``resolved`` once written. The ``*INCLUDE`` lines stay as
    they read, so the tree on disk is the same one, only the files' contents
    are new. Every file is rendered and written beside its target before the
    first is put in place, as :func:`write_structured` does; a file with no
    place on disk raises :class:`ValueError` before anything is written.

    A keyword the deck holds that no file lists yet is placed first (as
    :func:`write_structured` does), and a file that takes one in is written
    too, asked for or not -- otherwise the keyword would be in no file on disk.

    Returns each include file with the path it was written to.
    """
    if deck.includes is None:
        raise ValueError("deck has no include tree")
    sizes = {id(inc): len(inc.keywords) for inc in deck.includes}
    _home_strays(deck)
    files = list(deck.includes) if includes is None else list(includes)
    asked = {id(inc) for inc in files}
    files += [inc for inc in deck.includes
              if id(inc) not in asked and len(inc.keywords) != sizes[id(inc)]]
    targets = [(inc, in_place_path(deck, inc)) for inc in files]
    homeless = [inc.filename for inc, path in targets if path is None]
    if homeless:
        raise ValueError("no file on disk to write over for: " + ", ".join(homeless))
    texts: list[tuple[Path, str]] = []
    with formats.format_mode(formats.deck_mode(deck.long, deck.i10)), _resolving(deck):
        for inc, target in targets:
            preamble = deck.preamble if inc.is_master else inc.preamble
            keywords, raw = _with_raw(inc.keywords, deck, keep_unsupported, inc)
            texts.append((target, _render(
                keywords, preamble, restore_original=True, separators=separators,
                frame=inc.frame, raw=raw)))
    staged: list[tuple[Path, Path]] = []
    try:
        for target, text in texts:
            target = _landing(target)
            staged.append((_stage(target, text), target))
    except BaseException:
        for tmp, _target in staged:
            tmp.unlink(missing_ok=True)
        raise
    _commit(staged)
    for inc, target in targets:
        if inc.resolved is None:
            inc.resolved = target.resolve()
    return targets
