"""Read LS-DYNA ``d3plot`` / ``d3part`` binary result files.

This is a compact, numpy-only reader for the common structural ``d3plot`` (and
byte-for-byte identical ``d3part``) database: the *control header*, the geometry
(node coordinates + element connectivity + user ids) and the per-state results
(time, nodal displacement / velocity / acceleration, element result blocks and
the element-deletion table). It is deliberately smaller than a full LSTC-format
reader -- SPH, ALE, airbag-particle, rigid-body and rigid-road sections change
the state layout and are *rejected with a clear error* rather than mis-read, so a
result that parses is trustworthy.

The design mirrors :mod:`HBMToolbox.Tools.binout`: numeric data is pulled straight
into numpy with :func:`numpy.frombuffer` (no per-word ``struct`` unpacking). Each
member of the split family (``d3plot``, ``d3plot01``, ``d3plot02``, ...) is
*memory-mapped* rather than read, and every state field is taken as a strided
view over the members' runs of whole states -- so opening a database costs no
more than mapping it, and asking for one field reads that field rather than the
file it lives in.

The word layout follows the LS-DYNA database manual (``FEMBinaryOutput``); word
indices below are 0-based (``ndim`` at word 15, ``numnp`` at word 16, ...).

Examples
--------
    >>> d3 = D3plot("run/d3plot")                       # doctest: +SKIP
    >>> d3.n_states, d3.node_coordinates.shape           # doctest: +SKIP
    (12, (48123, 3))
    >>> xyz = d3.node_coordinates_at(-1)   # last-state geometry  # doctest: +SKIP
    >>> ke = d3.global_data[:, 1]          # per-state kinetic energy  # doctest: +SKIP
"""

from __future__ import annotations

import glob
import mmap
import operator
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique

#: Fortran (1-based) -> C (0-based) index shift applied to connectivity/part refs.
_FORTRAN_OFFSET = 1

#: Word value LS-DYNA writes as an end-of-section / end-of-file marker.
_EOF_MARKER = -999999.0

#: Fixed byte width of the 18-word titles in the part/interface title section --
#: always 72 bytes even in a double-precision file (manual note).
_TITLE_BYTES = 18 * 4

#: ``ntype`` codes in the part / contact-interface title section.
_NTYPE_TITLE = 90000          # secondary model title
_NTYPE_PART = 90001           # part ids + titles
_NTYPE_CONTACT = 90002        # contact-interface ids + titles
_NTYPE_ICFD = 90020           # ICFD part ids + titles
_NTYPE_D3PROP = 90100         # d3prop keyword dump
_NTYPES_TITLED = (_NTYPE_PART, _NTYPE_CONTACT, _NTYPE_ICFD)
_NTYPES_ALL = (_NTYPE_TITLE, *_NTYPES_TITLED, _NTYPE_D3PROP)
_NTYPES_ARRAY = np.array(_NTYPES_ALL, dtype=np.int64)

#: Words scanned per slice when the title section is searched for.
_SEARCH_CHUNK = 1 << 22

#: Filetype flag (header word 11): 1 = d3plot, 5 = d3part, 11 = d3eigv.
_FILETYPES = {1: "d3plot", 5: "d3part", 11: "d3eigv"}


def reader_lock(d3):
    """The lock a :class:`D3plot` holds while :meth:`D3plot.refresh` rebuilds its
    state runs -- or, for a stand-in without one, a context that holds nothing.
    Taken over a read that must see one number of states throughout."""
    import contextlib

    return getattr(d3, "_runs_lock", None) or contextlib.nullcontext()


class D3plotError(Exception):
    """Raised for a malformed d3plot or an unsupported (unreadable) section."""


class D3plotRestarted(D3plotError):
    """Raised by :meth:`D3plot.refresh` when the files on disk are no longer
    the run that was opened -- it was started again, or its files replaced: a
    member shrank or went, the control header changed, or a state already
    read now holds another time. Open the family again; the reader that
    raised it is not to be used further."""


def _family_files(path: str) -> list[str]:
    """Return the split-family members for ``path`` in read order.

    Given the base member ``d3plot`` (or ``d3part``), collect its numbered
    continuation files ``d3plot01``, ``d3plot02``, ... -- the states LS-DYNA
    could not fit in the base file. Given a continuation instead (``d3plot01``),
    the family is resolved from its base, so the states before it are not lost.
    An explicit glob is expanded as given; a base that has no continuations
    returns just itself.

    Examples
    --------
    >>> _family_files("nowhere/d3plot")
    ['nowhere/d3plot']
    """
    if any(c in path for c in "*?["):
        return sorted(glob.glob(path), key=_natural_key)
    base = _family_base(Path(path))
    # continuation files are the base name followed by 2+ digits (d3plot01, ...)
    members = [str(p) for p in base.parent.glob(base.name + "[0-9]*")
               if re.fullmatch(re.escape(base.name) + r"\d+", p.name)]
    return [str(base), *sorted(members, key=_natural_key)]


def _natural_key(path: str) -> list:
    """Sort key that reads runs of digits as numbers.

    After ``d3plot99`` LS-DYNA goes on with ``d3plot100``, which sorts between
    ``d3plot10`` and ``d3plot11`` as a string -- and puts its states there on
    the time axis.
    """
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path)]


def _family_base(path: Path) -> Path:
    """The base member of the family ``path`` continues, or ``path`` itself.

    A continuation is its base's name plus 2+ digits, and a base name may end in
    digits of its own (``crash2`` continues as ``crash201``), so the split is not
    read off the name alone: the longest prefix that exists as a file beside it
    wins. A continuation whose base is absent is read as a family of its own.
    """
    digits = len(path.name) - len(path.name.rstrip("0123456789"))
    for k in range(2, digits + 1):
        base = path.with_name(path.name[:-k])
        if base.name and base.is_file():
            return base
    return path


def _map_file(path: str) -> mmap.mmap:
    """Read-only memory map of one family member.

    The file handle is closed straight away: the mapping keeps the file alive on
    its own, so a reader does not sit on a descriptor per member for the life of
    the object. An empty member cannot be mapped and is reported rather than
    silently skipped, since a zero-length d3plot is a truncated run.
    """
    with open(path, "rb") as fh:
        try:
            return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError as exc:                 # zero-length file
            raise D3plotError(f"d3plot file is empty: {path}") from exc


def _digit(value: int, place: int) -> int:
    """Return the base-10 digit of ``value`` at ``place`` (0 = ones)."""
    return abs(int(value)) // (10 ** place) % 10


@dataclass
class D3plotHeader:
    """Parsed d3plot control header (the counts/flags that fix the layout)."""

    filetype: str = "d3plot"
    wordsize: int = 4
    itype: np.dtype = field(default_factory=lambda: np.dtype("<i4"))
    ftype: np.dtype = field(default_factory=lambda: np.dtype("<f4"))
    title: str = ""
    n_header_words: int = 64
    #: raw header words (0-based), signed, for anything not promoted to a field
    raw: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="<i8"))

    ndim: int = 3
    n_nodes: int = 0
    n_global_vars: int = 0
    n_parts: int = 0

    n_solids: int = 0
    n_solid_vars: int = 0
    n_solid_thermal_vars: int = 0
    solid_extra_nodes: bool = False

    n_beams: int = 0
    n_beam_vars: int = 0

    n_shells: int = 0
    n_shell_vars: int = 0

    n_thick_shells: int = 0
    n_thick_shell_vars: int = 0

    has_disp: bool = False
    has_vel: bool = False
    has_accel: bool = False
    has_temperature: bool = False
    has_temperature_layers: bool = False
    has_heat_flux: bool = False
    has_mass_scaling: bool = False
    has_temperature_gradient: bool = False
    has_residual_forces: bool = False

    #: NUMMAT from the material section (0 when the file carries none). Usually
    #: equal to :attr:`n_parts`, but it is what sizes that section, not n_parts.
    n_materials: int = 0

    has_numbering: bool = False
    n_numbering_words: int = 0
    #: Words of the extra node-connectivity section (8-node shells, 20-node
    #: hexas and the other higher-order solids) that sits between the user ids
    #: and the title section; 0 when the model has none.
    n_extra_connectivity_words: int = 0
    id_dtype: np.dtype = field(default_factory=lambda: np.dtype("<i4"))
    has_material_section: bool = False

    node_deletion: bool = False
    element_deletion: bool = False

    # -- element result-block layout (what sits inside n_shell_vars / n_solid_vars)
    n_shell_layers: int = 1
    n_shell_history_vars: int = 0
    n_solid_history_vars: int = 0
    has_shell_stress: bool = False
    has_shell_pstrain: bool = False
    has_shell_forces: bool = False
    has_shell_extra: bool = False
    has_solid_stress: bool = False
    has_solid_pstrain: bool = False
    has_element_strain: bool = False
    has_plastic_strain_tensor: bool = False
    has_thermal_strain_tensor: bool = False

    @property
    def n_solid_layers(self) -> int:
        """Integration points written per solid (8 for full-Gauss output, else 1)."""
        base = 6 * self.has_solid_stress + self.has_solid_pstrain + self.n_solid_history_vars
        return 8 if self.n_solid_vars // max(base, 1) >= 8 else 1


class D3plot:
    """Read an LS-DYNA ``d3plot`` / ``d3part`` result database.

    Parameters
    ----------
    filepath:
        Path to the base ``d3plot`` (or ``d3part``) file. Numbered continuation
        files (``d3plot01``, ...) are found and stitched automatically; a glob is
        also accepted.

    Attributes
    ----------
    header:
        The parsed :class:`D3plotHeader`.
    node_ids, node_coordinates:
        ``(n_nodes,)`` user ids and ``(n_nodes, 3)`` reference coordinates.
    element_shell_node_indexes / _solid_ / _beam_ / _tshell_:
        0-based connectivity into ``node_coordinates`` for each element family;
        the matching ``*_ids`` and ``*_part_indexes`` arrays give user ids and the
        0-based part index.
    part_ids, part_titles:
        Part user ids and, when present, their titles.
    n_states, times:
        Number of states and the ``(n_states,)`` time vector.

    Notes
    -----
    Nothing is read at open: each member is memory-mapped, and a field is a
    strided view over those maps, so only the pages a caller actually touches
    reach memory and the kernel may drop them again. :attr:`times` on a
    multi-gigabyte family therefore costs one word per state, not the database.
    A split family is the one case that copies, and only the columns asked for.

    The maps are released when the object is (or by :meth:`close`, which the
    context-manager form calls). While a member is mapped the file is open as
    far as the operating system is concerned, which on Windows means it cannot
    be deleted or overwritten until the reader is let go.
    """

    def __init__(self, filepath: str) -> None:
        self.filelist = _family_files(filepath)
        if not self.filelist or not Path(self.filelist[0]).is_file():
            raise D3plotError(f"d3plot file not found: {filepath}")
        # A run still going may just have started a member with nothing in it
        # yet: that one, and any after it, are left for :meth:`refresh`.
        while len(self.filelist) > 1 and os.path.getsize(self.filelist[-1]) == 0:
            self.filelist.pop()
        # Each member is memory-mapped, not read: a result family is the largest
        # thing in a run directory and reading it in meant its whole size in RAM
        # (twice, on the way through a join) before a single state was looked at.
        # Mapped, the pages the reader actually touches are the only ones that
        # ever reach memory, and the kernel can drop them again under pressure.
        self._maps: list[mmap.mmap] = [_map_file(f) for f in self.filelist]
        # The control header, the geometry and the numbering are all in the first
        # file, so the word offsets everything below reads at are offsets into it.
        self._buf = self._maps[0]

        self.arrays: dict[str, np.ndarray] = {}
        self.header = D3plotHeader()
        self._state_start = 0          # word offset of the first state
        self._words_per_state = 0
        self.n_states = 0
        self.part_titles: dict[int, str] = {}
        #: ``(map, byte offset, state count)`` per family member that holds states.
        self._runs: list[tuple[mmap.mmap, int, int]] = []
        #: The file of each run, for reads that go past the map (:meth:`read_node_coordinates`).
        self._run_files: list[str] = []
        #: Maps :meth:`refresh` replaced with longer ones. Kept, not closed:
        #: the geometry arrays are views into the first member's map, and a
        #: caller may hold views into the others.
        self._retired: list[mmap.mmap] = []
        #: The last state's time, as :meth:`_time_of_last` read it.
        self._last_time: float | None = None
        #: Held while :meth:`refresh` rebuilds the runs, and by
        #: :meth:`read_node_coordinates` to take them whole: a cache reads
        #: states ahead on a thread of its own while the window refreshes.
        self._runs_lock = threading.RLock()

        self._read_header()
        self._read_geometry()
        self._locate_states()
        self._drop_unfinished()             # a run opened while it is going
        self._last_time = self._time_of_last()
        self._shell_fields: dict[str, np.ndarray] | None = None
        self._solid_fields: dict[str, np.ndarray] | None = None

    def close(self) -> None:
        """Release owned views and close the files; the reader is no longer usable.

        Arrays retained by a caller keep their map open and remain readable.
        Call ``close()`` again after releasing them to retry those maps.
        """
        # These arrays (including the decoded field caches) borrow the maps.
        # Drop our references before close(), otherwise even an untouched
        # reader's node_coordinates makes mmap.close() raise BufferError.
        self.node_coordinates = None
        if hasattr(self, "element_solid_extra_nodes"):
            self.element_solid_extra_nodes = None
        self._shell_fields = None
        self._solid_fields = None
        self.arrays.clear()
        pending = []
        for m in [*self._maps, *self._retired]:
            try:
                m.close()
            except BufferError:
                pending.append(m)       # a caller still owns a numpy view
        self._maps = pending
        self._retired = []

    #: How much of the control header :meth:`refresh` compares, in words: the
    #: counts and flags that say what every state holds.
    _HEADER_WORDS = 64

    def refresh(self) -> int:
        """Take in the states written since the family was opened; how many.

        See :meth:`_refresh`, which this runs under the runs' lock.
        """
        with self._runs_lock:
            return self._refresh()

    def _refresh(self) -> int:
        """Take in the states written since the family was opened; how many.

        For a run still going: LS-DYNA appends states to the last member and
        starts new members as each fills, and nothing it has written changes
        afterwards. So the members that grew are mapped again (a map knows the
        length the file had when it was made), new members are mapped, and the
        states are located again -- the states before are where they were,
        and nothing is read but the tail of each member that grew.

        A state is counted only when the whole of it is on disk
        (:meth:`_states_in`), and a last state whose time goes back is left
        for the next refresh (:meth:`_drop_unfinished`). All or nothing: a
        refresh that raises leaves the reader as it was.

        Raises :class:`D3plotRestarted` when what is on disk is not the run
        that was opened any more; the caller opens the family again.
        """
        # Every size is checked before a byte of an old map is touched: a map
        # read past the end its file has *now* is not an exception but a
        # SIGBUS, and a run begun again truncates its files.
        files = _family_files(self.filelist[0])
        if files[:len(self.filelist)] != self.filelist:
            raise D3plotRestarted("a member of the d3plot family is gone")
        sizes = []
        for path in files:
            try:
                sizes.append(os.path.getsize(path))
            except OSError as exc:
                raise D3plotRestarted(f"{path} cannot be read any more") from exc
        for path, size, old in zip(files, sizes, self._maps, strict=False):
            if size < len(old):
                raise D3plotRestarted(f"{path} is shorter than it was")

        maps: list[mmap.mmap] = []
        for i, (path, size) in enumerate(zip(files, sizes, strict=True)):
            old = self._maps[i] if i < len(self._maps) else None
            if old is not None and size == len(old):
                maps.append(old)
            elif size == 0:
                break                   # just created: nothing in it, nor after it
            else:
                maps.append(_map_file(path))
        fresh = [m for m in maps if all(m is not o for o in self._maps)]
        # All or nothing: a reader that failed half way would go on being read
        # -- a window scrubs its states until the run is opened anew.
        kept = (self._maps, self._buf, self.filelist, self._runs, self._run_files,
                self.n_states, self._last_time)
        old_n, old_last = self.n_states, self._last_time
        try:
            words = self._HEADER_WORDS * self.header.wordsize
            if maps[0] is not self._maps[0] and maps[0][:words] != self._maps[0][:words]:
                raise D3plotRestarted("the control header has changed")
            self._maps = maps
            self._buf = maps[0]
            self.filelist = files[:len(maps)]
            self._locate_states()
            self._drop_unfinished()
            if self.n_states < old_n or (old_n and float(
                    self._state_columns(0, 1, state=old_n - 1)[0, 0]) != old_last):
                raise D3plotRestarted("the states already read hold other times")
        except BaseException:
            (self._maps, self._buf, self.filelist, self._runs, self._run_files,
             self.n_states, self._last_time) = kept
            for m in fresh:
                m.close()
            raise
        self._retired += [m for m in kept[0] if all(m is not n for n in maps)]
        self._last_time = self._time_of_last()
        # Decoded from the states there were; worked out again when asked.
        self._shell_fields = None
        self._solid_fields = None
        return self.n_states - old_n

    def first_state_end(self) -> int:
        """The byte in the first member where its first state ends, as this
        family is laid out: a run of the same model begun again holds no
        state while its first file is shorter than that."""
        return (self._state_start + self._words_per_state) * self.header.wordsize

    def _time_of_last(self) -> float | None:
        """The time of the last state counted, kept in Python so that
        :meth:`refresh` can compare it without reading an old map."""
        if not self.n_states:
            return None
        return float(self._state_columns(0, 1, state=self.n_states - 1)[0, 0])

    def _drop_unfinished(self) -> None:
        """Leave out a last state whose time is not finite or goes back
        before the one ahead of it -- what a state not yet written whole can
        show, a zero time after the run's first -- until a later
        :meth:`refresh` finds it whole. A time *equal* to the one before is
        kept: a finished run may end on a state at its last output's time."""
        if self.n_states < 2:
            return
        last, before = (float(self._state_columns(0, 1, state=k)[0, 0])
                        for k in (self.n_states - 1, self.n_states - 2))
        if np.isfinite(last) and last >= before:
            return
        buf, lo, n = self._runs[-1]
        if n > 1:
            self._runs[-1] = (buf, lo, n - 1)
        else:
            self._runs.pop()
            self._run_files.pop()
        self.n_states -= 1

    def __enter__(self) -> D3plot:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- low-level word access -------------------------------------------------

    def _ints(self, word: int, count: int) -> np.ndarray:
        h = self.header
        return np.frombuffer(self._buf, dtype=h.itype, count=count, offset=word * h.wordsize)

    def _floats(self, word: int, count: int) -> np.ndarray:
        h = self.header
        return np.frombuffer(self._buf, dtype=h.ftype, count=count, offset=word * h.wordsize)

    def _ids(self, word: int, count: int) -> np.ndarray:
        h = self.header
        return np.frombuffer(self._buf, dtype=h.id_dtype, count=count,
                             offset=word * h.wordsize).astype(np.int64)

    def _int(self, word: int) -> int:
        return int(self._ints(word, 1)[0])

    def _float(self, word: int) -> float:
        return float(self._floats(word, 1)[0])

    # -- header ----------------------------------------------------------------

    def _read_header(self) -> None:
        h = self.header
        if len(self._buf) < 64 * 4:
            raise D3plotError("file is too short to hold a d3plot header")

        # precision + filetype: word 11 sits at byte 44 (single) or 88 (double).
        for wordsize, itag, ftag in ((4, "<i4", "<f4"), (8, "<i8", "<f8")):
            code = int(np.frombuffer(self._buf, dtype=itag, count=1, offset=11 * wordsize)[0])
            base = code - 1000 if code > 1000 else code
            if base in _FILETYPES:
                h.wordsize, h.itype, h.ftype = wordsize, np.dtype(itag), np.dtype(ftag)
                h.filetype = _FILETYPES[base]
                # ids are 8-byte when the filetype flag is offset by 1000
                h.id_dtype = np.dtype("<i8") if code > 1000 else h.itype
                break
        else:
            raise D3plotError("not a d3plot/d3part file (unknown filetype flag)")

        h.n_header_words = 64 + max(0, self._int(57))
        h.raw = self._ints(0, h.n_header_words).astype(np.int64)
        raw = h.raw
        h.title = self._buf[: 10 * h.wordsize].split(b"\x00", 1)[0].decode(
            "ascii", "replace").strip()

        ndim = int(raw[15])
        if ndim in (8, 9) or 5 < ndim < 8:
            raise D3plotError(
                f"unsupported d3plot (ndim={ndim}): rigid-body / rigid-road decks "
                "are not handled by this reader")
        if ndim in (4, 5, 7):           # unpacked connectivity / material section
            h.has_material_section = ndim in (5, 7)
            ndim = 3
        if ndim not in (2, 3):
            raise D3plotError(f"invalid header ndim={raw[15]}")
        h.ndim = ndim

        h.n_nodes = int(raw[16])
        h.n_global_vars = int(raw[18])

        it = int(raw[19])
        h.has_mass_scaling = _digit(it, 1) == 1
        ones = _digit(it, 0)
        h.has_temperature = ones >= 1
        h.has_heat_flux = ones >= 2
        h.has_temperature_layers = ones >= 3
        h.has_disp = int(raw[20]) != 0
        h.has_vel = int(raw[21]) != 0
        h.has_accel = int(raw[22]) != 0

        h.n_solids = abs(int(raw[23]))
        h.solid_extra_nodes = int(raw[23]) < 0
        h.n_solid_vars = int(raw[27])
        h.n_beams = int(raw[28])
        h.n_beam_vars = int(raw[30])
        h.n_shells = int(raw[31])
        h.n_shell_vars = int(raw[33])
        h.n_solid_history_vars = int(raw[34])       # neiph
        h.n_shell_history_vars = int(raw[35])       # neips

        maxint = int(raw[36])
        if maxint <= -10000:
            h.element_deletion = True
            h.n_shell_layers = abs(maxint) - 10000
        elif maxint < 0:
            h.node_deletion = True
            h.n_shell_layers = abs(maxint)
        else:
            h.n_shell_layers = max(1, maxint)

        h.n_numbering_words = int(raw[39])
        h.has_numbering = h.n_numbering_words != 0
        h.n_thick_shells = int(raw[40])
        h.n_thick_shell_vars = int(raw[42])
        h.n_parts = int(raw[51])

        # ioshl1..4 (words 43-46): what result fields live inside the element blocks
        h.has_shell_stress = int(raw[43]) == 1000
        h.has_solid_stress = int(raw[43]) in (999, 1000)
        h.has_shell_pstrain = int(raw[44]) == 1000
        h.has_solid_pstrain = int(raw[44]) in (999, 1000)
        h.has_shell_forces = int(raw[45]) == 1000
        h.has_shell_extra = int(raw[46]) == 1000

        # idtdt (word 56): strain / strain-tensor flags and extra node fields
        idtdt = int(raw[56])
        h.has_temperature_gradient = _digit(idtdt, 0) == 1
        h.has_residual_forces = _digit(idtdt, 1) == 1
        h.has_plastic_strain_tensor = _digit(idtdt, 2) == 1
        h.has_thermal_strain_tensor = _digit(idtdt, 3) == 1
        h.has_element_strain = self._detect_element_strain(h, idtdt)

        if int(raw[37]) or int(raw[38]):
            raise D3plotError("d3plot with SPH data is not supported by this reader")
        if int(raw[54]):
            raise D3plotError("d3plot with airbag-particle data is not supported")
        if h.n_header_words > 65:
            h.n_solid_thermal_vars = int(raw[65])   # nt3d (extra header)
        h.n_extra_connectivity_words = self._extra_connectivity_words(raw)

    @staticmethod
    def _extra_connectivity_words(raw: np.ndarray) -> int:
        """Size of the extra node-connectivity section, in words.

        One record per element: its index plus its extra nodes. As in the
        lasso-python reader: nel48 (word 55) 8-node shells take 5 words, and the
        extra header's nel20 (64) hexas 13; nel27 (66), nel21p (68), nel15t (69)
        take 28 / 22 / 8 when ``quadr`` (74) is 1 or 2, and nel20t (71), nel40p
        (72), nel64 (73) take 21 / 41 / 65 when ``cubic`` (75) is set.
        """
        def word(i: int) -> int:
            return max(0, int(raw[i])) if len(raw) > i else 0

        n = 5 * word(55) + 13 * word(64)
        if word(74) in (1, 2):
            n += 28 * word(66) + 22 * word(68) + 8 * word(69)
        if word(75):
            n += 21 * word(71) + 41 * word(72) + 65 * word(73)
        return n

    @staticmethod
    def _detect_element_strain(h: D3plotHeader, idtdt: int) -> bool:
        """Whether the element blocks carry a strain tensor.

        Modern decks flag it explicitly in ``idtdt`` (5th digit); older decks did
        not, so it must be inferred from whatever shell/tshell words remain once
        the known layer + resultant fields are accounted for (the same heuristic
        LSTC readers use).
        """
        if idtdt > 100:
            return _digit(idtdt, 4) == 1
        per_layer = h.n_shell_layers * (
            6 * h.has_shell_stress + h.has_shell_pstrain + h.n_shell_history_vars)
        if h.n_shell_vars > 0:
            remainder = (h.n_shell_vars - per_layer
                         - 8 * h.has_shell_forces - 4 * h.has_shell_extra)
            return remainder > 1
        if h.n_thick_shell_vars > 0:
            return (h.n_thick_shell_vars - per_layer) > 1
        return False

    # -- geometry --------------------------------------------------------------

    def _read_geometry(self) -> None:
        h = self.header
        p = h.n_header_words

        if h.has_material_section:
            # NUMRBE, NUMMAT, then NUMMAT material-type flags (type 20 = rigid).
            # The count is NUMMAT as written *here*, not the header's part count:
            # this block sits ahead of the node coordinates, so sizing it wrong
            # shifts the coordinates, the connectivity and every state after them.
            n_mat = self._int(p + 1)
            if n_mat < 0 or (p + 2 + n_mat) * h.wordsize > len(self._buf):
                raise D3plotError(
                    f"d3plot material section claims {n_mat} materials, which does "
                    "not fit the file")
            h.n_materials = n_mat
            self.arrays["part_material_type"] = self._ints(p + 2, n_mat).copy()
            p += 2 + n_mat

        # node coordinates
        self.node_coordinates = self._floats(p, h.n_nodes * h.ndim).reshape(h.n_nodes, h.ndim)
        p += h.n_nodes * h.ndim

        # solids: 8 node ids + part id, optionally 2 extra nodes
        p = self._read_connectivity(p, h.n_solids, 9, 8, "solid")
        if h.solid_extra_nodes:
            self.element_solid_extra_nodes = self._ints(p, 2 * h.n_solids).reshape(h.n_solids, 2)
            p += 2 * h.n_solids
        # thick shells: 8 node ids + part id
        p = self._read_connectivity(p, h.n_thick_shells, 9, 8, "tshell")
        # beams: 5 node slots + part id
        p = self._read_connectivity(p, h.n_beams, 6, 5, "beam")
        # shells: 4 node ids + part id
        p = self._read_connectivity(p, h.n_shells, 5, 4, "shell")

        geometry_end = p
        narbs_end, read_end = self._read_numbering(p)
        self._state_start = self._locate_titles(geometry_end, narbs_end, read_end)

    def _read_connectivity(self, p: int, n_elem: int, stride: int, n_nodes: int,
                           kind: str) -> int:
        """Read an ``n_elem x stride`` connectivity block (nodes + trailing part)."""
        if n_elem <= 0:
            setattr(self, f"element_{kind}_node_indexes", np.zeros((0, n_nodes), np.int64))
            setattr(self, f"element_{kind}_part_indexes", np.zeros(0, np.int64))
            return p
        data = self._ints(p, n_elem * stride).reshape(n_elem, stride).astype(np.int64)
        setattr(self, f"element_{kind}_node_indexes", data[:, :n_nodes] - _FORTRAN_OFFSET)
        setattr(self, f"element_{kind}_part_indexes", data[:, n_nodes] - _FORTRAN_OFFSET)
        return p + n_elem * stride

    def _read_numbering(self, p: int) -> tuple[int, int]:
        """Read the user-id (ARBS) section; synthesise 1..n ids when absent.

        Returns where the section ends by the header's word count (narbs) and
        where it ends by what was actually read -- the two differ in files that
        count the six material-id pointer words differently, and the lasso
        reader advances by the second.
        """
        h = self.header
        if not h.has_numbering:
            self.node_ids = np.arange(1, h.n_nodes + 1, dtype=np.int64)
            for kind, n in (("solid", h.n_solids), ("beam", h.n_beams),
                            ("shell", h.n_shells), ("tshell", h.n_thick_shells)):
                setattr(self, f"element_{kind}_ids", np.arange(1, n + 1, dtype=np.int64))
            self.part_ids = np.arange(1, h.n_parts + 1, dtype=np.int64)
            return p, p

        start = p
        nsort = self._int(p)
        header_len = 16 if nsort < 0 else 10       # material-id ptrs add 6 words
        q = p + header_len
        width = max(1, h.id_dtype.itemsize // h.wordsize)    # words per id

        # The id blocks sit back to back in this order, each as long as its count.
        for attr, count in (("node_ids", h.n_nodes),
                            ("element_solid_ids", h.n_solids),
                            ("element_beam_ids", h.n_beams),
                            ("element_shell_ids", h.n_shells),
                            ("element_tshell_ids", h.n_thick_shells)):
            setattr(self, attr, self._ids(q, count))
            q += count * width
        # material/part ids are written three times (ordered, unordered, xref)
        self.part_ids = self._ids(q, h.n_parts)
        return start + h.n_numbering_words, q + 3 * h.n_parts * width

    def _locate_titles(self, geometry_end: int, narbs_end: int, read_end: int) -> int:
        """Find the title section and return the word where the states start.

        The section follows the user ids and the extra node-connectivity
        blocks, behind an end-of-file marker, but where exactly depends on
        header words files do not all keep to (narbs counts the material-id
        pointers or not). So the places it can be are tried -- the narbs-based
        end first, then the end of what was read, each with and without the
        extra-connectivity blocks -- and the first with a marker followed by a
        known ntype that parses wins. Failing that the geometry is searched
        (:meth:`_search_titles`). With no section the states start where the
        numbering and the extra-connectivity blocks end (after a marker, if
        there is one).
        """
        h = self.header
        extra = h.n_extra_connectivity_words
        tet = 2 * h.n_solids if h.solid_extra_nodes else 0   # again, after the ids
        candidates: list[int] = []
        for add in (0, extra, extra + tet, tet):
            for end in (narbs_end, read_end):
                if end + add not in candidates:
                    candidates.append(end + add)
        for k, c in enumerate(candidates):
            if self._is_eof(c) and self._ntype_at(c + 1):
                # Where the section has always been read: as before. Anywhere
                # else it must name the model's own parts, as a search hit must.
                found = self._scan_titles(c + 1, check_parts=k > 0)
                if found is not None:
                    return self._take_titles(found)
        found = self._search_titles(geometry_end, narbs_end)
        if found is not None:
            return self._take_titles(found)
        end = narbs_end + extra             # the extra connectivity is still there
        return end + 1 if self._is_eof(end) else end

    def _take_titles(self, found: tuple[int, dict[int, str] | None]) -> int:
        end, titles = found
        if titles is not None:
            self.part_titles = titles
        return end

    def _ntype_at(self, p: int) -> bool:
        """Whether the word at ``p`` is one of the title section's ntype codes."""
        if (p + 1) * self.header.wordsize > len(self._buf):
            return False
        return self._int(p) in _NTYPES_ALL

    def _scan_titles(self, p: int, *, check_parts: bool
                     ) -> tuple[int, dict[int, str] | None] | None:
        """Walk the title blocks from the first ntype at ``p``; nothing is kept.

        Returns ``(word after the section, part titles or None)``, or ``None``
        when a block does not fit the file -- or, with ``check_parts``, when a
        part block holds more parts than the model has or an id that is no part
        id: what a stray marker followed by a stray number looks like.
        """
        h = self.header
        nwords = len(self._buf) // h.wordsize
        rec_words = (h.itype.itemsize + _TITLE_BYTES) // h.wordsize
        titles: dict[int, str] | None = None
        while p < nwords:
            ntype = self._int(p)
            if ntype == _NTYPE_TITLE:
                p += 1 + _TITLE_BYTES // h.wordsize
            elif ntype in _NTYPES_TITLED:
                if p + 1 >= nwords:
                    return None
                count = self._int(p + 1)
                p += 2
                if count < 0 or p + count * rec_words > nwords:
                    return None
                if ntype == _NTYPE_PART:
                    ids, names = self._title_records(p, count)
                    ids = self._title_part_ids(ids)
                    if check_parts and h.has_numbering and (
                            count > h.n_parts or not np.isin(ids, self.part_ids).all()):
                        return None
                    titles = dict(zip(ids.tolist(), names, strict=True))
                p += count * rec_words
            elif ntype == _NTYPE_D3PROP:
                if p + 1 >= nwords:
                    return None
                nline = self._int(p + 1)
                p += 2 + nline * (20 * 4) // h.wordsize
                if nline < 0 or p > nwords:
                    return None
            else:
                break                    # first word of state data (a time value)
            if self._is_eof(p):
                p += 1
        return p, titles

    def _title_part_ids(self, ids: np.ndarray) -> np.ndarray:
        """The part user ids a part-title block's ids stand for.

        Most files key the titles by user id; some (seen with nsort < 0) by the
        internal part number 1..nmmat, the order of :attr:`part_ids` -- what the
        elements' part indexes count, too. User ids win where both would fit.
        """
        n = len(self.part_ids)
        if (not len(ids) or not self.header.has_numbering
                or np.isin(ids, self.part_ids).all()):
            return ids
        if ids.min() >= 1 and ids.max() <= n:
            return self.part_ids[ids - 1]
        return ids

    def _title_records(self, p: int, count: int) -> tuple[np.ndarray, list[str]]:
        """``count`` (id, 72-byte title) records at word ``p``."""
        h = self.header
        rec = np.dtype([("id", h.itype), ("title", f"S{_TITLE_BYTES}")])
        recs = np.frombuffer(self._buf, dtype=rec, count=count, offset=p * h.wordsize)
        names = [t.split(b"\x00", 1)[0].decode("ascii", "replace").strip()
                 for t in recs["title"]]
        return recs["id"].astype(np.int64), names

    def _search_titles(self, lo: int, start: int):
        """Look for a title section the expected places do not hold.

        An end-of-file marker word followed by a title ntype, from ``lo`` (the
        geometry's end) on: to the end of the data when the first member holds
        no whole state at ``start`` (a geometry-only base file, the states being
        in ``d3plot01``), else only through the first state's span -- a section
        sits ahead of the states, so it cannot lie further on. Vectorised, in
        slices. The first hit that parses and whose part ids are the model's
        wins.
        """
        h = self.header
        buf = self._buf
        wps = self._words_per_state_calc()
        data_end = self._real_end(buf, lo * h.wordsize, len(buf)) // h.wordsize
        hi = data_end
        if wps > 0 and self._states_in(buf, start * h.wordsize, len(buf),
                                       wps * h.wordsize) > 0:
            hi = min(hi, start + wps)
        hi = min(hi + 1, len(buf) // h.wordsize)        # the marker may end the data
        pos = lo
        while pos < hi:
            n = min(_SEARCH_CHUNK, hi - pos)
            if n < 2:
                break
            floats = np.frombuffer(buf, dtype=h.ftype, count=n, offset=pos * h.wordsize)
            hits = np.flatnonzero(floats[:-1] == _EOF_MARKER)
            if hits.size:
                ints = np.frombuffer(buf, dtype=h.itype, count=n,
                                     offset=pos * h.wordsize)
                for k in hits[np.isin(ints[hits + 1], _NTYPES_ARRAY)]:
                    found = self._scan_titles(pos + int(k) + 1, check_parts=True)
                    if found is not None:
                        return found
            pos += n - 1
        return None

    def _is_eof(self, p: int) -> bool:
        if (p + 1) * self.header.wordsize > len(self._buf):
            return False
        return abs(self._float(p) - _EOF_MARKER) < 1.0

    # -- states ----------------------------------------------------------------

    def _node_state_words(self) -> int:
        h = self.header
        n = (h.has_disp + h.has_vel + h.has_accel) * h.ndim
        if h.has_temperature:
            n += 3 if h.has_temperature_layers else 1
        if h.has_heat_flux:
            n += 3
        if h.has_mass_scaling:
            n += 1
        if h.has_temperature_gradient:
            n += 1
        if h.has_residual_forces:
            n += 6                       # residual forces (3) + moments (3)
        return n * h.n_nodes

    def _words_per_state_calc(self) -> int:
        h = self.header
        words = self._deletion_column()        # time, globals, nodes, elements
        if h.node_deletion:
            words += h.n_nodes
        elif h.element_deletion:
            words += h.n_solids + h.n_beams + h.n_shells + h.n_thick_shells
        return words

    def _n_state_shells(self) -> int:
        """Shell count in the state block (rigid shells carry no state data)."""
        return int(self.element_shell_has_state.sum())

    @property
    def element_shell_has_state(self) -> np.ndarray:
        """``(n_shells,)`` mask of the shells that have result data.

        Rigid shells (material type 20) are left out of the state block, so the
        shell fields have a row per ``True`` here, not per shell: their element
        ids are ``element_shell_ids[element_shell_has_state]``.
        """
        mask = np.ones(self.header.n_shells, dtype=bool)
        mat = self.arrays.get("part_material_type")
        if mat is not None and self.header.n_shells:
            mask &= ~np.isin(self.element_shell_part_indexes, np.flatnonzero(mat == 20))
        return mask

    #: How much of the buffer :meth:`_real_end` examines at a time, in bytes.
    _TAIL_SCAN = 1 << 20
    #: The first, small chunk of that scan; it doubles up to ``_TAIL_SCAN``.
    _TAIL_FIRST = 8 << 10

    def _real_end(self, buf, lo: int, hi: int) -> int:
        """Byte index one past the last non-zero byte in ``buf[lo:hi]``.

        LS-DYNA zero-pads each file to a 512-word block, so the real state data of
        a file ends at its last non-zero byte; everything after is padding.

        Scanned backwards in chunks that start at 8 KiB and double up to a
        megabyte, and not as one
        ``np.nonzero(region)`` over the whole thing: that reports *every* non-zero
        byte when only the last is wanted, at 8 bytes of index per non-zero byte
        of file -- several times the size of the very database it is opening,
        allocated on every open. The padding is a couple of kilobytes at most, so
        the small first chunk almost always answers it -- which matters with one
        state per member (hundreds of files) on a cold cache or a network share,
        where a megabyte per member is read for a few kilobytes of padding.
        """
        end = hi
        step = self._TAIL_FIRST
        while end > lo:
            start = max(lo, end - step)
            step = min(step * 2, self._TAIL_SCAN)
            chunk = np.frombuffer(buf, dtype=np.uint8, count=end - start,
                                  offset=start)
            if chunk.any():                     # no allocation until one hits
                return start + int(np.flatnonzero(chunk)[-1]) + 1
            end = start
        return lo

    def _locate_states(self) -> None:
        """Find each family member's run of whole states (padding stripped).

        A state never spans a file boundary, so each member holds a whole number
        of them -- the first after the geometry -- followed by the zero padding
        LS-DYNA writes out to a 512-word block. What is recorded is where each
        run starts and how many states it holds; nothing is copied and nothing is
        read, which is the point: the runs are spans of a memory map, and a state
        reaches memory only when a field actually asks for it.
        """
        self._words_per_state = self._words_per_state_calc()
        wps_bytes = self._words_per_state * self.header.wordsize
        self._runs = []
        self._run_files = []
        self.n_states = 0
        if wps_bytes <= 0:
            return

        state_start = self._state_start * self.header.wordsize
        for i, buf in enumerate(self._maps):
            lo = state_start if i == 0 else 0       # skip the geometry in file 0
            end = len(buf)
            if lo >= end:
                continue
            n = self._states_in(buf, lo, end, wps_bytes)
            if n:
                self._runs.append((buf, lo, n))
                self._run_files.append(self.filelist[i])
                self.n_states += n

    def _states_in(self, buf, lo: int, end: int, wps_bytes: int) -> int:
        """How many whole states one member holds from byte ``lo``.

        The data ends at the last non-zero byte, but the last state may end in
        zeros of its own -- an unloaded shell's energy, a deleted element's
        flag -- so the count is rounded *up* to whole states: rounded down, that
        state was dropped. What rounding up must not count is the end-of-file
        marker after the last state, or a state cut short by a truncated file.
        """
        data = self._real_end(buf, lo, end) - lo
        n = -(-data // wps_bytes)
        if n * wps_bytes > end - lo:                # no room for it: cut short
            n = data // wps_bytes
        if n:
            ftype = self.header.ftype
            time = np.frombuffer(buf, dtype=ftype, count=1,
                                 offset=lo + (n - 1) * wps_bytes)[0]
            if abs(float(time) - _EOF_MARKER) < 1.0:
                n -= 1
        return max(0, n)

    def _state_columns(self, col: int, width: int, *, state: int | None = None) -> np.ndarray:
        """``(n_states, width)`` of the state matrix, for one span of columns.

        Every state field is a span of columns -- the time is column 0, the
        displacement a block of ``3 * numnp`` -- so this is what all of them go
        through, and it is what keeps a d3plot from being read whole to answer a
        small question. On an unsplit family the result is a *strided view* into
        the map: asking for :attr:`times` touches one word per state rather than
        the gigabytes they sit in. A split family costs one copy of the wanted
        columns, and still never of the rest. With ``state`` only that row is
        returned, as a ``(1, width)`` view into its member, even for split files.
        """
        wps = self._words_per_state
        if state is not None:
            row = operator.index(state)
            if row < 0:
                row += self.n_states
            if not 0 <= row < self.n_states:
                raise IndexError(f"state {state} out of range for {self.n_states} states")
            for buf, lo, n in self._runs:
                if row < n:
                    return np.frombuffer(
                        buf, dtype=self.header.ftype, count=width,
                        offset=lo + (row * wps + col) * self.header.wordsize,
                    ).reshape(1, width)
                row -= n
        if not self._runs or width <= 0:
            return np.zeros((self.n_states, max(width, 0)), dtype=self.header.ftype)
        blocks = [
            np.frombuffer(buf, dtype=self.header.ftype, count=n * wps,
                          offset=lo).reshape(n, wps)[:, col:col + width]
            for buf, lo, n in self._runs
        ]
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)

    def _node_field(self, which: str, state: int | None = None) -> np.ndarray:
        """Slice a node vector field (disp/vel/accel) out of every state.

        ``(n_states, n_nodes, ndim)``; with ``state`` only that state, as
        ``(1, n_nodes, ndim)``.
        """
        rows = self.n_states if state is None else 1
        h = self.header
        col = 1 + h.n_global_vars
        # state node layout order: displacement, temperature, heat flux, mass
        # scaling, temperature gradient, residual forces/moments, then velocity
        # and acceleration.
        layout: list[tuple[str, bool, int]] = [("disp", h.has_disp, h.ndim * h.n_nodes)]
        if h.has_temperature:
            layout.append(("temp", True, (3 if h.has_temperature_layers else 1) * h.n_nodes))
        if h.has_heat_flux:
            layout.append(("flux", True, 3 * h.n_nodes))
        if h.has_mass_scaling:
            layout.append(("mass", True, h.n_nodes))
        if h.has_temperature_gradient:
            layout.append(("tempgrad", True, h.n_nodes))
        if h.has_residual_forces:
            layout.append(("resid", True, 6 * h.n_nodes))
        layout.append(("vel", h.has_vel, h.ndim * h.n_nodes))
        layout.append(("accel", h.has_accel, h.ndim * h.n_nodes))
        for name, present, width in layout:
            if not present:
                continue
            if name == which:
                return self._state_columns(col, width, state=state).reshape(
                    rows, h.n_nodes, h.ndim)
            col += width
        return np.zeros((rows, h.n_nodes, h.ndim), dtype=h.ftype)

    def _element_field(self, kind: str, state: int | None = None) -> np.ndarray:
        """Slice the raw per-element result block for one element family.

        ``(n_states, n_elements, n_vars)``; with ``state`` only that state's
        row, as ``(1, n_elements, n_vars)`` -- a view, also for a split family.
        """
        col, n_elem, n_vars = self._element_block(kind)
        rows = self.n_states if state is None else 1
        return self._state_columns(col, n_elem * n_vars, state=state).reshape(
            rows, n_elem, n_vars)

    #: The order of the element result blocks in a state.
    _BLOCK_ORDER = ("solid", "tshell", "beam", "shell")

    def _element_blocks(self) -> dict[str, tuple[int, int, int]]:
        """``{kind: (first column, elements, words per element)}`` of the element
        result blocks of a state, in :attr:`_BLOCK_ORDER` -- the one place their
        layout is worked out (the blocks, the history reads and the deletion
        table after them all go by it)."""
        h = self.header
        col = 1 + h.n_global_vars + self._node_state_words()
        col += h.n_solid_thermal_vars * h.n_solids
        spec = {"solid": (h.n_solids, h.n_solid_vars),
                "tshell": (h.n_thick_shells, h.n_thick_shell_vars),
                "beam": (h.n_beams, h.n_beam_vars),
                "shell": (self._n_state_shells(), h.n_shell_vars)}
        out = {}
        for name in self._BLOCK_ORDER:
            n_elem, n_vars = spec[name]
            out[name] = (col, n_elem, n_vars)
            col += n_elem * n_vars
        return out

    def _element_block(self, kind: str) -> tuple[int, int, int]:
        """``(first column, elements, words per element)`` of ``kind``'s block."""
        blocks = self._element_blocks()
        if kind not in blocks:
            raise KeyError(kind)
        return blocks[kind]

    def _state_gather(self, cols) -> np.ndarray:
        """``(n_states, len(cols))``: the given columns of every state.

        For a time history of a few nodes or elements: each member's states
        are a strided view, and only the wanted columns are gathered from it --
        never a copy of a whole block, which on a split family
        :meth:`_state_columns` would make before anything could be picked.
        """
        cols = np.asarray(cols, dtype=np.intp).ravel()
        with self._runs_lock:
            runs = list(self._runs)
        wps = self._words_per_state
        if not runs or not cols.size:
            return np.zeros((self.n_states, cols.size), dtype=self.header.ftype)
        parts = [np.frombuffer(buf, dtype=self.header.ftype, count=n * wps,
                               offset=lo).reshape(n, wps)[:, cols]
                 for buf, lo, n in runs]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _element_rows(self, kind: str, rows) -> np.ndarray:
        """``(n_states, len(rows), n_vars)`` raw results of some elements of
        ``kind`` (rows of :meth:`_element_field`), read with :meth:`_state_gather`."""
        col, _n_elem, n_vars = self._element_block(kind)
        rows = np.asarray(rows, dtype=np.intp).ravel()
        cols = col + rows[:, None] * n_vars + np.arange(n_vars)
        return self._state_gather(cols.ravel()).reshape(-1, rows.size, n_vars)

    def node_history(self, rows, which: str = "disp") -> np.ndarray:
        """``(n_states, len(rows), ndim)`` of a nodal vector over all states.

        ``rows`` index the d3plot's node table (``node_ids``); ``which`` is
        ``"disp"`` (the absolute position, as the d3plot writes it), ``"vel"``
        or ``"accel"``. Only those nodes' words are read. Zeros if the d3plot
        did not write it.
        """
        h = self.header
        rows = np.asarray(rows, dtype=np.intp).ravel()
        present = {"disp": h.has_disp, "vel": h.has_vel, "accel": h.has_accel}
        if which not in present:
            raise KeyError(which)
        if not present[which]:
            return np.zeros((self.n_states, rows.size, h.ndim), dtype=h.ftype)
        col = 1 + h.n_global_vars
        if which != "disp":
            # the node layout of _node_field: vel and accel follow everything else
            col += self._node_state_words() - (h.has_vel + h.has_accel) * h.ndim * h.n_nodes
            if which == "accel" and h.has_vel:
                col += h.ndim * h.n_nodes
        cols = col + rows[:, None] * h.ndim + np.arange(h.ndim)
        return self._state_gather(cols.ravel()).reshape(-1, rows.size, h.ndim)

    #: Where the first global variables are (LS-DYNA database manual: kinetic,
    #: internal and total energy, then the x, y, z velocity of the model).
    GLOBAL_NAMES = ("kinetic_energy", "internal_energy", "total_energy",
                    "x_velocity", "y_velocity", "z_velocity")

    #: The per-part blocks after :attr:`GLOBAL_NAMES`, each ``n_parts`` wide
    #: (velocity three times that), in the order the database writes them --
    #: the layout lasso-python's reader follows.
    PART_BLOCKS = (("internal_energy", 1), ("kinetic_energy", 1), ("velocity", 3),
                   ("mass", 1), ("hourglass_energy", 1))

    def global_history(self, *, hourglass: bool = False) -> dict[str, np.ndarray]:
        """The model's energies and velocity over the states, by name
        (:attr:`GLOBAL_NAMES`, as many of them as the d3plot wrote). With
        ``hourglass`` also ``hourglass_energy``, the parts' summed, when the
        parts' block holds it (:meth:`part_history`; read only when asked: it
        is several words per part and state). Read under the runs' lock, so
        every array has the same number of states."""
        with reader_lock(self):
            n = min(self.header.n_global_vars, len(self.GLOBAL_NAMES))
            data = self._state_gather(np.arange(1, 1 + n)).astype(np.float64)
            out = {name: data[:, i] for i, name in enumerate(self.GLOBAL_NAMES[:n])}
            if hourglass:
                parts = self.part_history(("hourglass_energy",))
                if "hourglass_energy" in parts:
                    out["hourglass_energy"] = parts["hourglass_energy"].sum(axis=1)
        return out

    def part_history(self, names=None) -> dict[str, np.ndarray]:
        """Per part over the states: ``internal_energy``, ``kinetic_energy``,
        ``mass``, ``hourglass_energy`` ``(n_states, n_parts)`` and ``velocity``
        ``(n_states, n_parts, 3)``, the parts in :attr:`part_ids` order -- as
        many of the blocks as the global variables have room for (an older or
        smaller output stops early; nothing is guessed past it). ``names``
        limits what is read to those blocks. Read under the runs' lock, so
        every block has the same number of states."""
        h = self.header
        n_parts = int(h.n_parts)
        out: dict[str, np.ndarray] = {}
        if n_parts <= 0 or h.n_global_vars < len(self.GLOBAL_NAMES):
            return out
        at = len(self.GLOBAL_NAMES)
        with reader_lock(self):            # every block over the same states
            for name, width in self.PART_BLOCKS:
                words = width * n_parts
                if at + words > h.n_global_vars:
                    break
                if names is None or name in names:
                    block = self._state_gather(np.arange(1 + at, 1 + at + words))
                    block = block.astype(np.float64)
                    out[name] = block.reshape(-1, n_parts, 3) if width == 3 else block
                at += words
        return out

    def _deletion_column(self) -> int:
        """Column of the deletion table: right after the last element block."""
        col, n_elem, n_vars = self._element_blocks()[self._BLOCK_ORDER[-1]]
        return col + n_elem * n_vars

    # -- element deletion ------------------------------------------------------

    #: Order of the families in the element-deletion table (MDLOPT = 2) --
    #: not the order of the result blocks, which puts beams before shells.
    _DELETION_ORDER = ("solid", "tshell", "shell", "beam")

    @property
    def has_deletion(self) -> bool:
        """Whether the states say which elements (or nodes) were deleted."""
        return bool(self.header.element_deletion or self.header.node_deletion)

    def element_alive(self, kind: str, state: int | None = None, *,
                      rows=None) -> np.ndarray:
        """Which elements of ``kind`` are still in the model, as bools.

        ``kind`` is ``solid``, ``tshell``, ``shell`` or ``beam``. A row per
        element of the geometry section -- every shell, rigid ones too, in
        :attr:`element_shell_ids` order (unlike the shell result fields). With
        ``state`` it is ``(n_elements,)``, otherwise ``(n_states, n_elements)``.
        ``rows`` (indices into that order) asks for those elements only, and
        reads only their flags -- a time history of a few elements does not
        read the whole table of every state.

        Read from the deletion table LS-DYNA writes with MDLOPT = 2 (a flag
        per element, 0 = deleted). With MDLOPT = 1 (a flag per *node*) an
        element counts as deleted once any of its nodes is. A d3plot with
        neither table reports every element alive. Taken under the runs' lock:
        a :meth:`refresh` cannot rebuild the states half way through.
        """
        h = self.header
        counts = {"solid": h.n_solids, "tshell": h.n_thick_shells,
                  "shell": h.n_shells, "beam": h.n_beams}
        if kind not in counts:
            raise KeyError(kind)
        with self._runs_lock:
            flags = self._alive(kind, counts, state, rows)
        return flags[0] if state is not None else flags

    def _alive(self, kind: str, counts: dict, state, rows) -> np.ndarray:
        """:meth:`element_alive` as ``(n_states or 1, n_elements or len(rows))``,
        the caller holding the runs' lock."""
        h = self.header
        n = counts[kind]
        picked = None if rows is None else np.asarray(rows, dtype=np.intp).ravel()
        n_rows = self.n_states if state is None else 1

        def columns(col: int, width: int, sub) -> np.ndarray:
            if sub is None:
                return self._state_columns(col, width, state=state)
            if state is None:                    # every state: those words only
                return self._state_gather(col + sub)
            return self._state_columns(col, width, state=state)[:, sub]   # a view

        if h.element_deletion:
            col = self._deletion_column()
            for name in self._DELETION_ORDER:
                if name == kind:
                    break
                col += counts[name]
            return columns(col, n, picked) != 0
        conn = getattr(self, f"element_{kind}_node_indexes", None)
        if not h.node_deletion or conn is None or not n:
            return np.ones((n_rows, n if picked is None else picked.size), dtype=bool)
        conn = np.asarray(conn)
        if kind == "beam":                      # the 3rd..5th slots are no nodes
            conn = conn[:, :2]
        if picked is None:
            nodes = columns(self._deletion_column(), h.n_nodes, None) != 0
            local = conn
        else:
            conn = conn[picked]
            used = sorted_unique(conn)
            nodes = columns(self._deletion_column(), h.n_nodes, used) != 0
            local = np.searchsorted(used, conn)
        flags = np.ones((nodes.shape[0], local.shape[0]), dtype=bool)
        for col in range(local.shape[1]):
            flags &= nodes[:, local[:, col]]
        return flags

    def node_alive(self, state: int | None = None) -> np.ndarray:
        """Which nodes are still in the model (MDLOPT = 1), as bools.

        ``(n_nodes,)`` with ``state``, otherwise ``(n_states, n_nodes)``; every
        node alive when the d3plot has no node-deletion table.
        """
        h = self.header
        with self._runs_lock:
            if h.node_deletion:
                flags = self._state_columns(self._deletion_column(), h.n_nodes,
                                            state=state) != 0
            else:
                flags = np.ones((self.n_states if state is None else 1, h.n_nodes),
                                dtype=bool)
        return flags[0] if state is not None else flags

    # -- named field decoding --------------------------------------------------

    def _decode_solids(self, state: int | None = None, *,
                       block: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Split the raw solid block into named fields (cached for all states).

        Per solid the block is ``n_solid_layers`` integration points wide; each
        carries (when present) 6 stress components, effective plastic strain and
        ``NEIPH`` history variables -- the trailing 6 of which are the strain
        tensor when strain output is on.

        With ``state`` the fields of that state alone (state axis of length 1,
        nothing cached): a fringe of one state then never touches the others,
        which on a split family would be a copy of every state's block.
        ``block`` decodes raw rows read elsewhere instead (``(states, elements,
        n_solid_vars)``, :meth:`_element_rows`), not cached either.
        """
        if (state is None and block is None
                and getattr(self, "_solid_fields", None) is not None):
            return self._solid_fields
        h = self.header
        rows = self.n_states if state is None else 1
        n = self._n_state_solids()
        given = block is not None
        if block is not None:
            rows, n = block.shape[:2]
        fields: dict[str, np.ndarray] = {}
        if n and h.n_solid_vars:
            layers = h.n_solid_layers
            raw = self._element_field("solid", state) if block is None else block
            block = raw.reshape(rows, n, layers, h.n_solid_vars // layers)
            i = 0
            if h.has_solid_stress:
                fields["stress"] = block[:, :, :, :6]
                i += 6
            if h.has_solid_pstrain:
                fields["effective_plastic_strain"] = block[:, :, :, i]
                i += 1
            history = block[:, :, :, i:i + h.n_solid_history_vars]
            if h.has_element_strain and history.shape[-1] >= 6:
                fields["strain"] = history[:, :, :, -6:]
                history = history[:, :, :, :-6]
            fields["history_variables"] = history
        if state is None and not given:
            self._solid_fields = fields
        return fields

    def _decode_shells(self, state: int | None = None, *,
                       block: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Split the raw shell block into named fields (cached for all states).

        The block is a per-through-thickness-layer part (``n_shell_layers`` ×
        (6 stress + pstrain + ``NEIPS`` history)) followed by element-level data:
        force resultants, thickness, the 2×6 surface strain tensor and internal
        energy. ``state`` and ``block`` as for :meth:`_decode_solids`.
        """
        if (state is None and block is None
                and getattr(self, "_shell_fields", None) is not None):
            return self._shell_fields
        h = self.header
        rows = self.n_states if state is None else 1
        n = self._n_state_shells()
        given = block is not None
        if block is not None:
            rows, n = block.shape[:2]
        fields: dict[str, np.ndarray] = {}
        if n and h.n_shell_vars:
            if block is None:
                block = self._element_field("shell", state)  # (rows, n, nv2d)
            per_layer = 6 * h.has_shell_stress + h.has_shell_pstrain + h.n_shell_history_vars
            n_layer_words = h.n_shell_layers * per_layer
            layer = block[:, :, :n_layer_words].reshape(
                rows, n, h.n_shell_layers, per_layer)
            rest = block[:, :, n_layer_words:]

            j = 0
            if h.has_shell_stress:
                fields["stress"] = layer[:, :, :, :6]
                j += 6
            if h.has_shell_pstrain:
                fields["effective_plastic_strain"] = layer[:, :, :, j]
                j += 1
            if h.n_shell_history_vars:
                fields["history_variables"] = layer[:, :, :, j:j + h.n_shell_history_vars]

            k = 0
            if h.has_shell_forces:
                fields["bending_moment"] = rest[:, :, 0:3]
                fields["shear_force"] = rest[:, :, 3:5]
                fields["normal_force"] = rest[:, :, 5:8]
                k += 8
            if h.has_shell_extra:
                fields["thickness"] = rest[:, :, k]
                k += 3                                       # thickness + 2 reserved
            if h.has_element_strain and rest.shape[-1] >= k + 12:
                fields["strain"] = rest[:, :, k:k + 12].reshape(rows, n, 2, 6)
                k += 12
            if h.has_shell_extra and rest.shape[-1] > k:
                fields["internal_energy"] = rest[:, :, k]
        if state is None and not given:
            self._shell_fields = fields
        return fields

    def _n_state_solids(self) -> int:
        return self.header.n_solids

    @staticmethod
    def _select_layer(array: np.ndarray, layer, *, tensor: bool) -> np.ndarray:
        """Index the through-thickness (last-but-N) layer axis of a shell field.

        ``array`` has the layer axis at ``-2`` for a tensor field (``..., layer,
        comp``) or ``-1`` for a scalar field (``..., layer``) -- said by
        ``tensor``, not read off the shape: a scalar field over six integration
        points ends in a 6 as well. ``layer`` may be an int, ``None`` (keep
        all), or ``"bottom"``/``"mid"``/``"top"``.
        """
        if layer is None:
            return array
        axis = -2 if tensor else -1
        n_layers = array.shape[axis]
        idx = {"bottom": 0, "mid": n_layers // 2, "top": n_layers - 1}.get(layer, layer)
        return np.take(array, idx, axis=axis)

    # -- public API ------------------------------------------------------------

    @property
    def times(self) -> np.ndarray:
        """``(n_states,)`` state time vector."""
        return self._state_columns(0, 1)[:, 0].astype(np.float64)

    @property
    def global_data(self) -> np.ndarray:
        """``(n_states, n_global_vars)`` global variables (energies, forces, ...)."""
        h = self.header
        return self._state_columns(1, h.n_global_vars)

    @property
    def displacement(self) -> np.ndarray:
        """``(n_states, n_nodes, ndim)`` nodal displacement (empty if not written)."""
        return self._node_field("disp") if self.header.has_disp else self._empty_node()

    def node_velocity_at(self, state: int) -> np.ndarray:
        """``(n_nodes, ndim)`` nodal velocity at ``state`` (zeros if not written)."""
        return self._node_field("vel", state)[0]

    def node_acceleration_at(self, state: int) -> np.ndarray:
        """``(n_nodes, ndim)`` nodal acceleration at ``state`` (zeros if not written)."""
        return self._node_field("accel", state)[0]

    @property
    def velocity(self) -> np.ndarray:
        """``(n_states, n_nodes, ndim)`` nodal velocity (empty if not written)."""
        return self._node_field("vel") if self.header.has_vel else self._empty_node()

    @property
    def acceleration(self) -> np.ndarray:
        """``(n_states, n_nodes, ndim)`` nodal acceleration (empty if not written)."""
        return self._node_field("accel") if self.header.has_accel else self._empty_node()

    def _empty_node(self) -> np.ndarray:
        return np.zeros((self.n_states, self.header.n_nodes, self.header.ndim),
                        dtype=self.header.ftype)

    @property
    def element_shell_data(self) -> np.ndarray:
        """``(n_states, n_state_shells, n_shell_vars)`` raw shell result block
        (a row per shell in :attr:`element_shell_has_state`)."""
        return self._element_field("shell")

    @property
    def element_solid_data(self) -> np.ndarray:
        """``(n_states, n_solids, n_solid_vars)`` raw solid result block."""
        return self._element_field("solid")

    @property
    def element_beam_data(self) -> np.ndarray:
        """``(n_states, n_beams, n_beam_vars)`` raw beam result block."""
        return self._element_field("beam")

    @property
    def element_tshell_data(self) -> np.ndarray:
        """``(n_states, n_tshells, n_tshell_vars)`` raw thick-shell result block."""
        return self._element_field("tshell")

    # -- named shell / solid result fields -------------------------------------

    def shell_stress(self, state: int | None = None, layer=None) -> np.ndarray:
        """Shell Cauchy stress ``(σxx, σyy, σzz, σxy, σyz, σzx)``.

        Shape ``(n_states, n_shells, n_layers, 6)``; ``state`` (int) drops the
        state axis and ``layer`` (int / ``"bottom"``/``"mid"``/``"top"``) drops
        the through-thickness axis.
        """
        return self._select_layer(self._shell("stress", state), layer,
                                  tensor=True)

    def shell_effective_plastic_strain(self, state: int | None = None,
                                       layer=None) -> np.ndarray:
        """Shell effective plastic strain ``(n_states, n_shells, n_layers)``."""
        return self._select_layer(
            self._shell("effective_plastic_strain", state), layer,
            tensor=False)

    def shell_strain(self, state: int | None = None) -> np.ndarray:
        """Shell surface strain tensor ``(n_states, n_shells, 2, 6)`` (inner/outer)."""
        return self._shell("strain", state)

    def shell_thickness(self, state: int | None = None) -> np.ndarray:
        """Current shell thickness ``(n_states, n_shells)`` (needs IOSHL4 output)."""
        return self._shell("thickness", state)

    def solid_stress(self, state: int | None = None, layer=None) -> np.ndarray:
        """Solid Cauchy stress ``(n_states, n_solids, n_layers, 6)``."""
        return self._select_layer(self._solid("stress", state), layer,
                                  tensor=True)

    def solid_effective_plastic_strain(self, state: int | None = None,
                                       layer=None) -> np.ndarray:
        """Solid effective plastic strain ``(n_states, n_solids, n_layers)``."""
        return self._select_layer(
            self._solid("effective_plastic_strain", state), layer,
            tensor=False)

    def solid_strain(self, state: int | None = None, layer=None) -> np.ndarray:
        """Solid strain tensor ``(n_states, n_solids, n_layers, 6)`` (needs ISTRN)."""
        return self._select_layer(self._solid("strain", state), layer,
                                  tensor=True)

    def _shell(self, name: str, state: int | None = None) -> np.ndarray:
        """A named shell field, all states -- or one, its state axis dropped."""
        fields = self._decode_shells(state)
        if name not in fields:
            raise D3plotError(
                f"shell field '{name}' is not present in this d3plot "
                "(the corresponding output flag was not set)")
        return fields[name] if state is None else fields[name][0]

    def _solid(self, name: str, state: int | None = None) -> np.ndarray:
        """A named solid field, all states -- or one, its state axis dropped."""
        fields = self._decode_solids(state)
        if name not in fields:
            raise D3plotError(
                f"solid field '{name}' is not present in this d3plot "
                "(the corresponding output flag was not set)")
        return fields[name] if state is None else fields[name][0]

    @staticmethod
    def von_mises(stress: np.ndarray) -> np.ndarray:
        """Von Mises equivalent stress from a ``(..., 6)`` stress tensor.

        Component order is LS-DYNA's ``(xx, yy, zz, xy, yz, zx)``. Works on any
        array whose last axis is the 6 tensor components (a single element, a
        layer, a whole state, ...), reducing that axis away.
        """
        s = np.asarray(stress)
        xx, yy, zz, xy, yz, zx = (s[..., i] for i in range(6))
        return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
                       + 3.0 * (xy ** 2 + yz ** 2 + zx ** 2))

    @staticmethod
    def max_principal_strain(strain: np.ndarray, *,
                             engineering_shear: bool = False) -> np.ndarray:
        """First (maximum) principal strain from a ``(..., 6)`` strain tensor.

        Component order is LS-DYNA's ``(xx, yy, zz, xy, yz, zx)``. The largest
        eigenvalue of the symmetric strain tensor is returned, reducing the
        6-component axis away (works on a single element, a nodal-averaged
        tensor, a whole state, ...).

        ``engineering_shear`` halves the off-diagonal terms: set it when the
        d3plot stores *engineering* shear strains ``gamma`` (so the tensor shear
        is ``gamma / 2``). The correct convention is solver/version dependent --
        verify against LS-PrePost -- because it scales the principal values.
        """
        s = np.asarray(strain, dtype=np.float64)
        xx, yy, zz, xy, yz, zx = (s[..., i] for i in range(6))
        f = 0.5 if engineering_shear else 1.0
        xy, yz, zx = xy * f, yz * f, zx * f
        mat = np.empty(s.shape[:-1] + (3, 3), dtype=np.float64)
        mat[..., 0, 0], mat[..., 1, 1], mat[..., 2, 2] = xx, yy, zz
        mat[..., 0, 1] = mat[..., 1, 0] = xy
        mat[..., 1, 2] = mat[..., 2, 1] = yz
        mat[..., 0, 2] = mat[..., 2, 0] = zx
        if not s.shape[:-1]:                       # a single tensor -> scalar
            return np.linalg.eigvalsh(mat)[-1]
        return np.linalg.eigvalsh(mat)[..., -1]    # eigvalsh sorts ascending

    def node_coordinates_at(self, state: int) -> np.ndarray:
        """Deformed ``(n_nodes, ndim)`` geometry at ``state`` (displacement is
        absolute nodal position in a d3plot, so this returns it directly, falling
        back to the reference mesh when no displacement was written)."""
        if self.header.has_disp:
            h = self.header
            # Absolute nodal positions are the first node field in each state.
            # Slice the requested member before gathering across the family.
            return self._state_columns(1 + h.n_global_vars, h.n_nodes * h.ndim,
                                       state=state).reshape(h.n_nodes, h.ndim)
        return self.node_coordinates.copy()

    def read_node_coordinates(self, state: int) -> np.ndarray:
        """:meth:`node_coordinates_at`, as a copy read from the file itself.

        The same numbers, but read with ``readinto`` rather than through the
        memory map: a page fault on a slow disk -- a network share, a run
        directory not yet in the page cache -- then waits *without* Python's
        global lock, so a thread reading states ahead
        (:class:`~HBMToolbox.Tools.d3plot_states.StateCache`)
        does not stall the one drawing them. ``(n_nodes, ndim)`` of the file's
        own float type.
        """
        h = self.header
        if not h.has_disp:
            return self.node_coordinates.copy()
        with self._runs_lock:           # whole, not half rebuilt by refresh()
            runs, files, n_states = list(self._runs), list(self._run_files), self.n_states
        row = operator.index(state)
        if row < 0:
            row += n_states
        if not 0 <= row < n_states:
            raise IndexError(f"state {state} out of range for {n_states} states")
        count = h.n_nodes * h.ndim
        out = np.empty(count, dtype=h.ftype)
        for (_buf, lo, n), path in zip(runs, files, strict=True):
            if row < n:
                offset = lo + (row * self._words_per_state + 1 + h.n_global_vars) * h.wordsize
                with open(path, "rb", buffering=0) as fh:
                    fh.seek(offset)
                    view = memoryview(out).cast("B")
                    got = 0
                    while got < len(view):
                        chunk = fh.readinto(view[got:])
                        if not chunk:
                            raise D3plotError(f"{path}: state {state} is cut short")
                        got += chunk
                return out.reshape(h.n_nodes, h.ndim)
            row -= n
        raise IndexError(f"state {state} out of range for {self.n_states} states")

    def part_id_of_state_index(self, kind: str) -> np.ndarray:
        """User part id for every row of ``kind``'s state data (``shell``/``solid``/...).

        A row per element, except for shells: rigid shells carry no state data,
        so theirs are left out (:attr:`element_shell_has_state`) and the ids line
        up with :attr:`element_shell_data` and the shell fields row for row.
        """
        idx = getattr(self, f"element_{kind}_part_indexes")
        if kind == "shell":
            idx = idx[self.element_shell_has_state]
        return self.part_ids[idx]

    def map_nodes_to_deck(self, deck) -> np.ndarray:
        """Return, for each d3plot node, its row in ``deck.geometry`` node table.

        Aligns results to a parsed keyword :class:`~HBMToolbox.DynaParser` deck by
        user node id. Missing ids map to ``-1``.
        """
        deck_ids, _ = deck.geometry.node_coordinate_table()
        if not len(deck_ids):                     # a deck with no *NODE: nothing maps
            return np.full(len(self.node_ids), -1, dtype=np.int64)
        order = np.argsort(deck_ids)
        pos = np.clip(np.searchsorted(deck_ids[order], self.node_ids),
                      0, len(deck_ids) - 1)
        row = order[pos]
        row[deck_ids[row] != self.node_ids] = -1
        return row

    def to_deck(self, parts: Sequence[int] | None = None, *, beams: bool = False):
        """Reconstruct a keyword :class:`~HBMToolbox.DynaParser.model.deck.Deck`
        from this d3plot's own mesh.

        Builds ``*NODE``, ``*PART`` and the shell/solid ``*ELEMENT_*`` tables
        from the result file's reference geometry, so a d3plot can be surfaced and
        exported (USD / Blender) with no matching keyword deck. ``parts``
        optionally restricts the build to those part ids. Part titles are carried
        over when the d3plot has them; thick shells are omitted, and so are
        beams unless ``beams`` is true, as neither contributes to an exported
        part surface.

        ``beams`` adds the d3plot's beam block as ``*ELEMENT_BEAM`` on its end
        nodes N1, N2 -- what a viewer wants, so that line elements are seen.
        LS-DYNA writes discrete elements (springs, dampers) and seatbelts into
        that block too, with nothing in the file to tell them from beams, so
        they all come back as beams. A row whose end nodes are not both in the
        node table (a spring to ground) is left out.

        The nodes keep their d3plot user ids, so the states from
        :meth:`node_coordinates_at` stamp straight onto the surface to animate it,
        exactly as when a keyword deck is supplied.
        """
        from HBMToolbox.DynaParser.keywords.node import NodeKeyword
        from HBMToolbox.DynaParser.model.deck import Deck

        wanted = None if parts is None else {int(p) for p in parts}
        wanted_arr = None if wanted is None else np.fromiter(
            wanted, dtype=np.int64, count=len(wanted))

        deck = Deck()
        coords = np.asarray(self.node_coordinates, dtype=np.float64)
        if coords.shape[1] < 3:                       # 2-D geometry -> pad z = 0
            coords = np.column_stack(
                [coords, np.zeros((len(coords), 3 - coords.shape[1]))])
        deck.add(NodeKeyword.from_arrays(self.node_ids, coords))

        for pid in self.part_ids.tolist():
            if wanted is None or pid in wanted:
                deck.add_part(int(pid), self.part_titles.get(int(pid), ""))

        for kind in ("shell", "solid"):
            conn = getattr(self, f"element_{kind}_node_indexes")
            if not len(conn):
                continue
            eids = getattr(self, f"element_{kind}_ids")
            pids = self.part_ids[getattr(self, f"element_{kind}_part_indexes")]
            node_rows = self.node_ids[conn]           # (n, k) user ids, vectorised
            if wanted_arr is not None:
                keep = np.isin(pids, wanted_arr)
                eids, pids, node_rows = eids[keep], pids[keep], node_rows[keep]
            if len(eids):
                deck.add_element_arrays(kind, eids, pids, node_rows)
        if beams and len(self.element_beam_node_indexes):
            ends = self.element_beam_node_indexes[:, :2]
            pids = self.part_ids[self.element_beam_part_indexes]
            keep = ((ends >= 0) & (ends < len(self.node_ids))).all(axis=1)
            if wanted_arr is not None:
                keep &= np.isin(pids, wanted_arr)
            if keep.any():
                deck.add_element_arrays("beam", self.element_beam_ids[keep],
                                        pids[keep], self.node_ids[ends[keep]])
        return deck

    def summary(self) -> str:
        """One-line-per-fact human summary of the database."""
        h = self.header
        lines = [
            f"{h.filetype}  '{h.title}'  ({h.wordsize * 8}-bit)",
            f"  nodes={h.n_nodes}  parts={h.n_parts}",
            f"  solids={h.n_solids}  shells={h.n_shells}  beams={h.n_beams}"
            f"  tshells={h.n_thick_shells}",
            f"  states={self.n_states}"
            + (f"  t=[{self.times[0]:g}..{self.times[-1]:g}]" if self.n_states else ""),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"D3plot({self.filelist[0]!r}, nodes={self.header.n_nodes}, "
                f"states={self.n_states})")
