"""Read LS-DYNA ``binout`` output files.

This module merges the low-level LSDA reader (originally ``lsda_py3.py`` from
LSTC) and the high-level :class:`Binout` convenience wrapper into one file, and
optimises the read path for very large binouts:

* numeric data is read straight into numpy via :func:`numpy.frombuffer`
  (:meth:`Symbol.read_array`) instead of element-by-element ``struct.unpack``;
* time-history variables are read into a pre-allocated ``(n_states, width)``
  array rather than a Python list that is copied at the end;
* per-directory state ordering and the time vector are cached, so reading several
  variables (or :meth:`Binout.as_df`, which reads data + ids + time) does not
  re-scan every state each time.

``pandas`` (for :meth:`Binout.as_df`) and ``h5py`` (for :meth:`Binout.save_hdf5`)
are imported lazily, so the module only needs numpy to import.
"""

from __future__ import annotations

import glob
import mmap
import os
import re
import struct
import threading
from pathlib import Path

import numpy as np

# pylint: skip-file  (the LSDA reader below is ancient LSTC code, kept verbatim)


class LsdaError(Exception):
    """Raised when the on-disk data-type sizes are not what we expect."""


#: LSDA numeric type code -> numpy dtype character (matches _Diskfile.packtype).
_NP_CODE = {
    1: "i1", 2: "i2", 3: "i4", 4: "i8",
    5: "u1", 6: "u2", 7: "u4", 8: "u8",
    9: "f4", 10: "f8",
}


class _Diskfile:
    """
    Handles all the low level file I/O.  Nothing here should be
    called directly by a user.
    """

    packsize = [0, "b", "h", 0, "i", 0, 0, 0, "q"]
    packtype = [0, "b", "h", "i", "q", "B", "H", "I", "Q", "f", "d", "s"]
    sizeof = [0, 1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 1]

    def __init__(self, name, mode):
        self.mode = mode  # file open mode (r,r+,w,w+)
        self.name = name  # file name
        self.ateof = 0  # 1 if the file pointer is at EOF
        self.fp = open(name, mode + "b")
        #: Held across every seek+read pair at read time. The file pointer is
        #: one per file and shared by every thread reading through this object
        #: -- a GUI reading a run's health while a worker reads its criteria --
        #: so a seek in one thread between another's seek and read hands that
        #: one somebody else's bytes. The mmap path needs none (a slice has no
        #: position); this guards what does not go through it: strings, links,
        #: and a file that could not be mapped.
        self.lock = threading.Lock()
        if mode[0] == "r":
            s = self.fp.read(8)
            if len(s) < 8:
                self.fp.close()
                raise LsdaError(
                    f"{name}: not a readable binout member (only {len(s)} bytes; "
                    "truncated or still being written?)")
            header = struct.unpack("BBBBBBBB", s)
            if header[0] > 8:
                self.fp.seek(header[0])
        else:
            header = [8, 8, 8, 1, 1, 0, 0, 0]
            # Determine if my native ordering is big or little endian....
            b = struct.unpack("bbbb", struct.pack("i", 1))
            if b[0]:
                header[5] = 1
            else:
                header[5] = 0
        self.lengthsize = header[1]
        self.offsetsize = header[2]
        self.commandsize = header[3]
        self.typesize = header[4]
        if header[5] == 0:
            self.ordercode = ">"
        else:
            self.ordercode = "<"
        self.ounpack = self.ordercode + _Diskfile.packsize[self.offsetsize]
        self.lunpack = self.ordercode + _Diskfile.packsize[self.lengthsize]
        self.lcunpack = (
            self.ordercode
            + _Diskfile.packsize[self.lengthsize]
            + _Diskfile.packsize[self.commandsize]
        )
        self.tolunpack = (
            self.ordercode
            + _Diskfile.packsize[self.typesize]
            + _Diskfile.packsize[self.offsetsize]
            + _Diskfile.packsize[self.lengthsize]
        )
        self.comp1 = self.typesize + self.offsetsize + self.lengthsize
        self.comp2 = self.lengthsize + self.commandsize + self.typesize + 1
        if mode[0] != "r":
            # Write initial header and ST offset command.
            s = bytes("", "UTF-8")
            for h in header:
                s = s + struct.pack("B", h)
            self.fp.write(s)
            self.writecommand(17, Lsda.SYMBOLTABLEOFFSET)
            self.writeoffset(17, 0)
            self.lastoffset = 17

        # Memory-map read-only files so the many small, scattered data reads
        # (one per output state) become zero-copy memoryview slices instead of
        # a seek()+read() syscall pair each. Falls back to plain file I/O if the
        # mapping cannot be created (e.g. an empty file).
        self.mm = None
        self.mv = None
        if mode[0] == "r":
            try:
                if os.fstat(self.fp.fileno()).st_size > 0:
                    self.mm = mmap.mmap(self.fp.fileno(), 0, access=mmap.ACCESS_READ)
                    self.mv = memoryview(self.mm)
            except (ValueError, OSError):
                self.mm = None
                self.mv = None

    def close(self):
        """Release the mmap (and its view) and close the file."""
        if self.mv is not None:
            self.mv.release()
            self.mv = None
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:
                # a numpy view into the mapping is still alive; leave it mapped
                pass
            else:
                self.mm = None
        if not self.fp.closed:
            self.fp.close()

    def readcommand(self):
        """Read a LENGTH,COMMAND pair from the file at the current location"""
        s = self.fp.read(self.lengthsize + self.commandsize)
        return struct.unpack(self.lcunpack, s)

    def writecommand(self, length, cmd):
        """Write a LENGTH,COMMAND pair to the file at the current location"""
        s = struct.pack(self.lcunpack, length, cmd)
        self.fp.write(s)

    def readoffset(self):
        """Read an OFFSET from the file at the current location"""
        s = self.fp.read(self.offsetsize)
        return struct.unpack(self.ounpack, s)[0]

    def writeoffset(self, offset, value):
        """Write an OFFSET to the file at the given location"""
        self.fp.seek(offset, 0)
        s = struct.pack(self.ounpack, value)
        self.fp.write(s)
        self.ateof = 0

    def writelength(self, length):
        """Write a LENGTH to the file at the current location"""
        s = struct.pack(self.lunpack, length)
        self.fp.write(s)

    def writecd(self, directory):
        """Write a whole CD command to the file at the current location"""
        length = self.lengthsize + self.commandsize + len(directory)
        s = struct.pack(self.lcunpack, length, Lsda.CD)
        self.fp.write(s)
        if isinstance(directory, str):
            self.fp.write(bytes(directory, "utf-8"))
        else:
            self.fp.write(directory)

    def writestentry(self, r):
        """Write a VARIABLE command (symbol table entry) to the file at
        the current location"""
        length = (
            2 * self.lengthsize + self.commandsize + len(r.name) + self.typesize + self.offsetsize
        )
        s = struct.pack(self.lcunpack, length, Lsda.VARIABLE)
        self.fp.write(s)
        if isinstance(r.name, str):
            self.fp.write(bytes(r.name, "utf-8"))
        else:
            self.fp.write(r.name)
        s = struct.pack(self.tolunpack, r.type, r.offset, r.length)
        self.fp.write(s)

    def writedata(self, sym, data):
        """Write a DATA command to the file at the current location"""
        nlen = len(sym.name)
        length = (
            self.lengthsize
            + self.commandsize
            + self.typesize
            + 1
            + nlen
            + self.sizeof[sym.type] * sym.length
        )
        sym.offset = self.fp.tell()
        self.fp.write(struct.pack(self.lcunpack, length, Lsda.DATA))
        self.fp.write(struct.pack("bb", sym.type, nlen) + bytes(sym.name, "utf-8"))
        fmt = f"{self.ordercode}{sym.length}{self.packtype[sym.type]}"
        self.fp.write(struct.pack(fmt, *data))
        sym.file = self


class Symbol:
    """
    A directory tree structure.  A Symbol can be a directory (type==0)
    or data
    """

    def __init__(self, name="", parent=0):
        self.name = name  # name of var or directory
        self.type = 0  # data type
        self.offset = 0  # offset of DATA record in file
        self.length = 0  # number of data entries, or # of children
        self.file = 0  # which file the data is in
        self.children = {}  # directory contents
        self.parent = parent  # directory that holds me
        if parent:
            parent.children[name] = self
            parent.length = len(parent.children)

    def path(self):
        """Return absolute path for this Symbol"""
        if not self.parent:
            return "/"
        sym = self
        ret = "/" + sym.name
        while sym.parent and sym.parent.name != "/":
            sym = sym.parent
            ret = "/" + sym.name + ret
        return ret

    def get(self, name):
        """Return the Symbol with the indicated name.  The name can be
        prefixed with a relative or absolute path"""
        # If I am just a variable, let my parent handle this
        if self.type != 0:
            return self.parent.get(name)
        # If I have this variable, return it
        if name in self.children:
            return self.children[name]
        # If name has a path component, then look for it there
        if name[0] == "/":  # absolute path
            parts = name.split("/")[1:]
            sym = self
            while sym.parent:
                sym = sym.parent
            for i in range(len(parts)):
                if parts[i] in sym.children:
                    sym = sym.children[parts[i]]
                else:
                    return None
            return sym
        if name[0] == ".":  # relative path
            parts = name.split("/")[1:]
            # Throw out any "." in the path -- those are just useless....
            parts = filter(lambda p: p != ".", parts)
            if len(parts) == 0:
                return self
            sym = self
            for i in range(parts):
                if parts[i] == "..":
                    if sym.parent:
                        sym = sym.parent
                elif parts[i] in sym:
                    sym = sym.children[parts[i]]
                else:
                    return None
            return sym
        # Not found
        return None

    def lread(self, start=0, end=2000000000):
        """Read data from the file.
        If this symbol is a DIRECTORY, this returns a sorted list of the
        contents of the directory, and "start" and "end" are ignored.
        Otherwise, read and return data[start:end] (including start but
        not including end -- standard Python slice behavior).
        This routine does NOT follow links."""
        if self.type == 0:  # directory -- return listing
            return sorted(self.children.keys())
        end = min(end, self.length)
        if end < 0:
            end = self.length + end
        if start > self.length:
            return ()
        if start < 0:
            start = self.length + start
        if start >= end:
            return ()
        size = _Diskfile.sizeof[self.type]
        pos = self.offset + self.file.comp2 + len(self.name) + start * size
        fmt = f"{(self.file.ordercode)}{end - start}{_Diskfile.packtype[self.type]}"
        with self.file.lock:
            self.file.fp.seek(pos)
            self.file.ateof = 0
            data = self.file.fp.read(size * (end - start))
        if self.type == Lsda.LINK:
            return struct.unpack(fmt, data)[0]
        else:
            return struct.unpack(fmt, data)

    def read(self, start=0, end=2000000000):
        """Read data from the file.  Same as lread, but follows links"""
        return _resolve_link(self).lread(start, end)

    def read_raw(self, start=0, end=2000000000):
        """Read data from the file and return as bytestring"""
        if self.type == 0:  # directory -- return listing
            return sorted(self.children.keys())
        end = min(end, self.length)
        if end < 0:
            end = self.length + end
        if start > self.length:
            return ()
        if start < 0:
            start = self.length + start
        if start >= end:
            return ()
        size = _Diskfile.sizeof[self.type]
        pos = self.offset + self.file.comp2 + len(self.name) + start * size
        nbytes = size * (end - start)
        f = self.file
        if f.mv is not None:  # zero-copy slice of the memory-mapped file
            return f.mv[pos : pos + nbytes]
        with f.lock:
            f.fp.seek(pos)
            f.ateof = 0
            return f.fp.read(nbytes)

    def read_array(self, start=0, end=2000000000):
        """Read numeric data straight into a numpy array (follows links).

        Much faster than :meth:`read` for large records: the raw bytes are
        interpreted with :func:`numpy.frombuffer` using the file's byte order,
        avoiding a per-element ``struct.unpack``. Returns a 1-D array (empty if
        out of range; the sorted child names if this symbol is a directory).
        """
        sym = _resolve_link(self)
        if sym.type == 0:  # directory -- return listing
            return np.array(sorted(sym.children.keys()))
        raw = sym.read_raw(start, end)
        if not raw:  # empty selection / out of range
            return np.empty(0, dtype=np.dtype(_NP_CODE.get(sym.type, "f8")))
        dtype = np.dtype(sym.file.ordercode + _NP_CODE[sym.type])
        return np.frombuffer(raw, dtype=dtype)


#: Largest hole between two reads that is still fetched as one (bytes). Over a
#: network drive reading a few hundred kilobytes nobody asked for is cheaper
#: than a second round trip (latency x bandwidth: 1-5 ms x 100 MB/s); much
#: more and a narrow selection from big states starts to read the whole file.
COALESCE_GAP = 256 << 10
#: Largest single block read (bytes); bounds the buffer held at a time.
COALESCE_BLOCK = 64 << 20
#: Blocks in flight at once. ``os.pread`` has no file pointer and lets go of
#: the GIL, so on a network drive the round trips of several blocks overlap;
#: at most this many block buffers are alive at a time.
COALESCE_THREADS = 4


def _coalesce_enabled() -> bool:
    """False when ``HBMTOOLBOX_BINOUT_COALESCE`` is 0/off/false/no."""
    return os.environ.get("HBMTOOLBOX_BINOUT_COALESCE", "1").strip().lower() not in (
        "0", "off", "false", "no",
    )


def _pread_full(f, pos: int, nbytes: int) -> bytes:
    """*nbytes* at *pos* of an open _Diskfile; no shared file pointer."""
    fd = f.fp.fileno()
    chunks = []
    while nbytes > 0:
        part = os.pread(fd, nbytes, pos)
        if not part:
            raise LsdaError(
                f"{f.name}: unexpected end of file at byte {pos} "
                "(truncated or still being written?)")
        chunks.append(part)
        pos += len(part)
        nbytes -= len(part)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _as_run(columns: np.ndarray) -> slice | None:
    """*columns* as a slice, when it is one ascending run of indices."""
    if columns.ndim != 1 or columns.size == 0 or columns.dtype.kind not in "iu":
        return None
    first, last = int(columns[0]), int(columns[-1])
    if first < 0 or last - first != columns.size - 1:
        return None
    if columns.size > 1 and not np.all(np.diff(columns) == 1):
        return None
    return slice(first, last + 1)


def _column_clusters(cols: np.ndarray, itemsize: int, gap: int) -> list[tuple]:
    """``[(first, count, out, src)]``: the ranges of a row that hold *cols*, each read as
    one; columns closer than *gap* bytes share a range, farther ones are a range of their
    own (two entities far apart are two small reads, not the span between them).
    ``out`` are the positions in the result the range fills, ``src`` the columns within
    the range they come from."""
    order = np.argsort(cols, kind="stable")
    ordered = cols[order]
    breaks = np.flatnonzero((np.diff(ordered) - 1) * itemsize > gap) + 1
    clusters = []
    for part in np.split(np.arange(len(ordered)), breaks):
        first = int(ordered[part[0]])
        count = int(ordered[part[-1]]) - first + 1
        clusters.append((first, count, order[part], ordered[part] - first))
    return clusters


def _resolve_link(var):
    """Follow a link to find what it finally resolves to"""
    ret = var
    while ret.type == Lsda.LINK:
        ret = ret.get(ret.lread())
    return ret


def _readentry(f, reclen, parent):
    """
    Read a VARIABLE record from the file, and construct the proper Symbol
    Users should never call this.
    """
    s = f.fp.read(reclen)
    n = reclen - f.comp1
    name = s[:n]
    # If parent already has a symbol by this name, orphan it....
    if name in parent.children:
        var = parent.children[name]
    else:
        var = Symbol(name, parent)
    (var.type, var.offset, var.length) = struct.unpack(f.tolunpack, s[n:])
    var.file = f


#: Name of a state directory (``d000001``) -- the one kind of directory two
#: members of a family may both name without meaning the same thing.
_STATE_DIR = re.compile(r"d\d+")


def _readsymboltable(lsda, f):
    """
    Read all the SYMBOLTABLEs in the current file
    Users should never call this.

    A state directory another member already filled is a state of its own,
    and gets a name of its own (``d000001@1``): a member that numbers its
    states from ``d000001`` again wrote its variables over the first member's
    otherwise, and those states were gone. ``metadata`` and the branches are
    shared and stay merged.
    """
    f.ateof = 0
    renamed = {}            # id(directory another member filled) -> this member's
    while 1:
        f.lastoffset = f.fp.tell()
        offset = f.readoffset()
        if offset == 0:
            return
        f.fp.seek(offset)
        (clen, cmd) = f.readcommand()
        if cmd != Lsda.BEGINSYMBOLTABLE:
            return
        while 1:
            (clen, cmd) = f.readcommand()
            clen = clen - f.commandsize - f.lengthsize
            if cmd == Lsda.CD:
                path = f.fp.read(clen)
                lsda.cd(path, 1)
                lsda.cwd = _own_state_dir(lsda.cwd, f, lsda.files, renamed)
            elif cmd == Lsda.VARIABLE:
                _readentry(f, clen, lsda.cwd)
            else:  # is end of symbol table...get next part if there is one
                break


def _own_state_dir(cwd, f, files, renamed):
    """*cwd*, or this member's own stand-in for a state directory it shares
    a name with (see :func:`_readsymboltable`)."""
    own = renamed.get(id(cwd))
    if own is not None:
        return own
    if not (isinstance(cwd.name, str) and _STATE_DIR.fullmatch(cwd.name)):
        return cwd
    if not any(child.type != 0 and child.file is not f for child in cwd.children.values()):
        return cwd
    own = Symbol(f"{cwd.name}@{files.index(f)}", cwd.parent)
    renamed[id(cwd)] = own
    return own


def _writesymboltable(lsda, f):
    """
    Collect all the symbols we want to write out, and sort
    them by path.  This is a bit strange: the symbols don't store
    the path, but build it when needed.  So build it, and store
    (symbol,path) pairs, then sort by path.  "path" returns the full
    path to the symbol, and we only want the directory it is in, so
    get the path of its parent instead.
    """
    if len(lsda.dirty_symbols) == 0:
        return

    slist = []
    for s in lsda.dirty_symbols:
        p = s.parent.path()
        slist.append((s, p))
    slist.sort(key=lambda x: x[1])
    lsda.dirty_symbols = set()

    # Move to end of the file and write the symbol table
    if not f.ateof:
        f.fp.seek(0, 2)
        f.ateof = 1
    start_st_at = f.fp.tell()
    f.writecommand(0, Lsda.BEGINSYMBOLTABLE)
    cwd = None

    # Write all records
    for s, path in slist:
        if path != cwd:
            cdcmd = _get_min_cd(cwd, path)
            f.writecd(cdcmd)
            cwd = path
        f.writestentry(s)

    # Finish ST: write END record, and patch up ST length
    cmdlen = f.offsetsize + f.lengthsize + f.commandsize
    f.writecommand(cmdlen, Lsda.ENDSYMBOLTABLE)
    nextoffset = f.fp.tell()
    f.writeoffset(nextoffset, 0)
    cmdlen = nextoffset + f.offsetsize - start_st_at
    f.fp.seek(start_st_at)
    f.writelength(cmdlen)

    # Purge symbol table, if we are only writing
    if f.mode == "w":
        cwd = lsda.cwd
        cwd.children = {}
        while cwd.parent:
            cwd.parent.children = {cwd.name: cwd}
            cwd = cwd.parent

    # And add link from previous ST
    f.writeoffset(f.lastoffset, start_st_at)
    f.lastoffset = nextoffset
    f.ateof = 0


def _get_min_cd(cwd, cd):
    """
    Given two absolute paths, return the shortest "cd" string that
    gets from the first (cwd) to the second (cd)
    """
    if cwd is None:
        return cd

    # Find common part of path
    have = cwd.split("/")[1:]
    want = cd.split("/")[1:]
    nhave = len(have)
    nwant = len(want)
    n = min(nhave, nwant)
    head = 0
    head_length = 0
    for i in range(n):
        if have[i] != want[i]:
            break
        head = i + 1
        head_length = head_length + len(have[i])
    if head == 0:
        return cd

    tail1 = nhave - head

    # Now see if "cd" is shorter than "../../tail_part"
    if 2 * tail1 >= head_length:
        return cd

    # nope, the ".." version is shorter....
    return tail1 * "../" + "/".join(want[head:])


class Lsda:
    """
    Main class: holds all the Symbols for an LSDA file, and has methods
    for reading data from and writing data to the file
    """

    CD = 2
    DATA = 3
    VARIABLE = 4
    BEGINSYMBOLTABLE = 5
    ENDSYMBOLTABLE = 6
    SYMBOLTABLEOFFSET = 7
    I1 = 1
    I2 = 2
    I4 = 3
    I8 = 4
    U1 = 5
    U2 = 6
    U4 = 7
    U8 = 8
    R4 = 9
    R8 = 10
    LINK = 11

    def __init__(self, files, mode="r"):
        """Creates the LSDA structure, opens the file and reads the
        SYMBOLTABLE (if reading), or creates the initial file contents
        (if writing).  "files" is a tuple of file names to be opened
        and treated as a single file.  All the %XXX continuation files
        will be automatically included.  "mode" is the file open mode:
        "r", "r+", "w", or "w+".  If a "w" mode is selected, "files"
        must contain only a single file name"""

        if not types_ok:
            raise LsdaError
        if not isinstance(files, (tuple, list)):
            files = (files,)
        self.files = []
        # Set before anything can raise: a file of the family that cannot be
        # opened or whose symbol table cannot be read leaves __init__ early,
        # and __del__ then flushed an object without ``fw`` -- an
        # AttributeError that hid the error that actually happened.
        self.fw = None

        if mode[0] == "r":
            # Open all the files in the list that is input, and anything
            # that looks like a continuation of one of them.
            nameset = set()
            for name in files:
                nameset.add(name)
                nameset = nameset.union(set(glob.glob(name + "%[0-9][0-9]*")))

            namelist = list(nameset)
            namelist.sort()
            self.root = Symbol("/")
            current = None
            try:
                for file in namelist:
                    current = file
                    self.files.append(_Diskfile(file, mode))
                for f in self.files:
                    current = f.name
                    # We are already positioned to read the SYMBOLTABLEOFFSET record
                    _, cmd = f.readcommand()
                    self.cwd = self.root
                    if cmd == Lsda.SYMBOLTABLEOFFSET:
                        _readsymboltable(self, f)
            except LsdaError:
                self.close_files()
                raise
            except (struct.error, ValueError, IndexError, OSError) as exc:
                self.close_files()
                raise LsdaError(
                    f"{current}: cannot read this binout member "
                    f"({type(exc).__name__}: {exc}); truncated or still being written?"
                ) from exc
        else:
            if len(files) > 1:
                return None  # can't open multiple files for WRITING
            self.files.append(_Diskfile(files[0], mode))
            self.root = Symbol("/")
        self.cwd = self.root
        self.dirty_symbols = set()
        self.lastpath = None
        self.mode = mode

        # writing will always be to the last one of the files
        if mode == "r":
            self.fw = None
            self.make_dirs = 0
        else:
            self.fw = self.files[-1]
            self.make_dirs = 1

    def close_files(self):
        for f in self.files:
            f.close()

    def __del__(self):  # close files
        # Also on a half-built object (see __init__): what failed is said by
        # the exception that left __init__, not by one raised here.
        if getattr(self, "fw", None) is not None:
            self.flush()
        for f in getattr(self, "files", ()):
            f.close()

    def cd(self, path, create=2):  # change CWD
        """Change the current working directory in the file.  The optional
        argument "create" is for internal use only"""
        if isinstance(path, bytes):
            path = path.decode("utf-8")
        if path == "/":
            self.cwd = self.root
            return self.root
        if path[-1] == "/":  # remove trailing /
            path = path[:-1]
        if path[0] == "/":  # absolute path
            path = path[1:]
            self.cwd = self.root
        if isinstance(path, bytes):
            path = str(path, "utf-8").split("/")
        else:
            path = path.split("/")

        for part in path:
            if part == "..":
                if self.cwd.parent:
                    self.cwd = self.cwd.parent
            elif part in self.cwd.children:
                self.cwd = self.cwd.children[part]
                if self.cwd.type != 0:  # component is a variable, not a directory!
                    self.cwd = self.cwd.parent
                    break
            elif create == 1 or (create == 2 and self.make_dirs == 1):
                self.cwd = Symbol(part, self.cwd)  # Create directory on the fly
            else:  # component in path is missing
                break
        return self.cwd

    def write(self, name, data_type, data):
        """Write a new DATA record to the file.  Creates and returns
        the Symbol for the data written"""
        if self.fw is None:
            return None

        # want a tuple, but if they hand us a single value that should work too...
        try:
            _ = data[0]
        except TypeError:
            data = (data,)
        pwd = self.cwd.path()
        if not self.fw.ateof:
            self.fw.fp.seek(0, 2)
            self.fw.ateof = 1
        if pwd != self.lastpath:
            cdcmd = _get_min_cd(self.lastpath, pwd)
            self.fw.writecd(cdcmd)
            self.lastpath = pwd

        # Overwrite existing symbol if there is one
        if name in self.cwd.children:
            sym = self.cwd.children[name]
        else:
            sym = Symbol(name, self.cwd)
        sym.type = data_type
        sym.length = len(data)
        self.fw.writedata(sym, data)
        self.dirty_symbols.add(sym)
        return sym

    def close(self):
        """Close the file"""
        self.flush()
        for f in self.files:
            f.close()
        self.files = []

    def get(self, path):
        """Return the Symbol with the indicated name.  The name can be
        prefixed with a relative or absolute path"""
        return self.cwd.get(path)

    def flush(self):  # write ST and flush file
        """Write a SYMBOLTABLE as needed for any new DATA, and flush the file"""
        if self.fw is None or self.fw.fp.closed:
            return
        _writesymboltable(self, self.fw)
        self.fw.fp.flush()

    def filesize(self):
        """Returns the current size, on disk, of the file we are currently
        writing to.  Returns 0 for files that are opened readonly"""
        if self.fw is None:
            return 0
        if not self.fw.ateof:
            self.fw.fp.seek(0, 2)
            self.fw.ateof = 1
        return self.fw.fp.tell()

    def nextfile(self):  # Open next file in sequence
        """Flush the current output file and open the next file in the
        sequence"""
        if self.fw is None:
            return None
        if not self.fw.fp.closed:
            _writesymboltable(self, self.fw)
            self.fw.fp.flush()
        parts = self.fw.name.split("%")
        if len(parts) == 1:
            ret = 1
            newname = parts[0] + "%001"
        else:
            ret = int(parts[1]) + 1
            newname = f"{parts[0]}%{ret:03d}"
        if self.mode == "w":
            self.fw = _Diskfile(newname, "w")
        else:
            self.fw = _Diskfile(newname, "w+")
        self.files.append(self.fw)
        self.lastpath = None
        return ret


# Sanity-check that this platform's struct sizes match what LSDA assumes.
types = [("b", 1), ("h", 2), ("i", 4), ("q", 8), ("f", 4), ("d", 8)]
types_ok = 1
for _a, _b in types:
    if len(struct.pack(_a, 17)) != _b:
        print(f"LSDA: initialization error -- type {_a} has wrong length")
        types_ok = 0


def expand_family(pattern: str) -> str:
    """Widen a single binout member to the whole split family.

    LS-DYNA splits a binout database over several files: sibling members
    (``binout0000``, ``binout0001``, ...) and, for each, ``%nnn`` continuation
    files (``binout0000%001``). :class:`Binout`/:class:`Lsda` already pick up the
    ``%nnn`` continuations of every file they are given, but not the sibling
    members. So if ``pattern`` names one existing member, return a glob covering
    the family (``binout*``); explicit globs and non-existent paths are passed
    through unchanged.

    Examples
    --------
    >>> expand_family("binout*")            # already a glob -- unchanged
    'binout*'
    """
    if any(c in pattern for c in "*?["):  # already a glob -- trust the user
        return pattern
    p = Path(pattern)
    if not p.is_file():
        return pattern
    # strip a trailing run of digits from the name: binout0000 -> binout
    base = re.sub(r"\d+$", "", p.name)
    if base == p.name:  # no trailing digits (e.g. plain "binout"); LSDA handles %nnn
        return pattern
    return str(p.with_name(base + "[0-9]*"))


class Binout:
    """Read binouts from LS-DYNA.

    Parameters
    ----------
    filepath : str
        Path to the binout to read. May contain ``*`` (glob) to select several
        continuation files.

    Attributes
    ----------
    filelist : list of str
        The files that were opened.
    lsda : Lsda
        The underlying LSDA reader.
    lsda_root : Symbol
        Root symbol, like a root directory over the binout contents.

    Examples
    --------
    Read a single binout and inspect it::

        from HBMToolbox.Tools import Binout
        binout = Binout("path/to/binout0000")
        binout.read()                       # -> ['glstat', 'secforc', ...]
        binout.read("glstat")               # -> ['time', 'eroded_kinetic_energy', ...]
        binout.read("secforc", "x_force")   # -> np.ndarray (n_states, n_ids)

    A glob pattern reads several continuation files as one::

        binout = Binout("path/to/binout*")

    As a context manager it closes its files on the way out::

        with Binout("path/to/binout*") as binout:
            time = binout.read("glstat", "time")
    """

    def __init__(self, filepath: str):
        self.filelist = glob.glob(filepath)
        if not self.filelist:
            raise OSError("No file was found.")

        self.lsda = Lsda(self.filelist, "r")
        self.lsda_root = self.lsda.root
        # cache of per-directory state ordering: id(dir_symbol) -> (states, order, time)
        self._state_cache: dict[int, tuple] = {}

    def close(self) -> None:
        """Release the memory maps and close the files (idempotent).

        They also go when the object does, but a batch over many runs should
        not have to wait for the collector to give back its descriptors.
        """
        self.lsda.close()
        self._state_cache.clear()

    def __enter__(self) -> Binout:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def read(self, *path, columns=None) -> list[str] | str | np.ndarray:
        """Read data from the binout (top to low level).

        Depending on ``path`` this returns:

        * ``read()`` -- list of top-level directories,
        * ``read(dir, ...)`` -- list of sub-directories / variable names,
        * ``read(dir, ..., variable)`` -- the data as a numpy array (or string).

        Examples
        --------
        ::

            binout.read()                        # ['swforc']
            binout.read("swforc")                # ['title', 'ids', 'shear', ...]
            binout.read("swforc", "shear").shape # (n_states, n_ids)
            binout.read("swforc", "ids")         # array([52890, 52891, ...])
            binout.read("swforc", "date")        # '11/05/2013'

        *columns* selects entity columns of a time-history variable, and does
        it **while the states are read** rather than afterwards::

            binout.read("elout", "solid", "eps_xx", columns=brain_cols)

        which is not the same as slicing the result. A branch holds every
        element the deck asked output for, and a criterion usually wants one
        organ out of it: read whole and sliced after, the full-width array is
        built and thrown away once per channel -- and it is the largest thing
        in the process while it exists. PVP reads twelve channels that way.
        """
        return self._decode_path(path, columns)

    def as_df(self, *args) -> pd.DataFrame:  # noqa: F821  (pandas imported lazily)
        """Read a time-history variable and return it as a pandas object.

        A 1-D variable becomes a :class:`pandas.Series` indexed by time; a
        2-D (id-dependent) variable becomes a :class:`pandas.DataFrame` whose
        columns are the entity ids and whose index is time -- also when the
        branch has just one entity, which :meth:`read` hands back 1-D.

        Raises
        ------
        ValueError
            if the data is not a numpy array, or its length does not match the
            time vector.
        """
        import pandas as pd

        data = self.read(*args)
        if not isinstance(data, np.ndarray):
            raise ValueError(f"data is not a numpy array but has type '{type(data)}'")

        time_array = self.read(*args[:-1], "time")
        if data.shape[0] != time_array.shape[0]:
            raise ValueError("data series length does not match time array length")

        time_pdi = pd.Index(time_array, name="time")

        # A branch of one entity reads back 1-D, like a variable that has no
        # entities at all; it is still that entity's column.
        if data.ndim == 1 and args[-1] not in ("ids", "time") \
                and "ids" in self.read(*args[:-1]):
            if len(self.read_first(*args[:-1], "ids")) == 1:
                data = data[:, None]

        if data.ndim > 1:
            # read_first, not read: a branch like rbdout or elout writes its
            # ids into every state, and read() hands those back as an
            # (n_states, n_ids) array -- one row of column names per state.
            if args[0] == "rcforc":
                ids = [
                    (str(i) + "m") if j else (str(i) + "s")
                    for i, j in zip(
                        self.read_first("rcforc", "ids"),
                        self.read_first("rcforc", "side"),
                        strict=False,
                    )
                ]
            else:
                ids = self.read_first(*args[:-1], "ids")
            # Build the frame in one allocation: column i is data[:, i], matching
            # the previous per-column ``df[str(id)] = data.T[i]`` assignment, but
            # without the repeated inserts that fragment the frame.
            df = pd.DataFrame(data, index=time_pdi, columns=[str(j) for j in ids])
        else:
            df = pd.Series(data, index=time_pdi, name=args[-1])

        return df

    def _decode_path(self, path, columns=None):
        """Resolve a path to either a directory listing or a data array."""
        i_level = len(path)

        if i_level == 0:  # root subfolders
            return self._bstr_to_str(list(self.lsda_root.children.keys()))

        # try resolving the path as a directory; on failure it must be a variable
        try:
            dir_symbol = self._get_symbol(self.lsda_root, path)
            if "metadata" in dir_symbol.children:
                return self._collect_variables(dir_symbol)
            return self._bstr_to_str(list(dir_symbol.children.keys()))
        except ValueError:
            return self._get_variable(path, columns)

    def _get_symbol(self, symbol, path):
        """Resolve ``path`` to a Symbol below ``symbol`` (recursively)."""
        if symbol is None:
            raise ValueError("Symbol may not be none.")
        if len(path) == 0:
            return symbol
        sub_path = list(path)
        next_symbol_name = sub_path.pop(0)
        next_symbol = symbol.get(next_symbol_name)
        if next_symbol is None:
            raise ValueError(f"Cannot find: {next_symbol_name}")
        return self._get_symbol(next_symbol, sub_path)

    def _state_info(self, dir_symbol):
        """Return ``(state_symbols, order, time)`` for a directory, cached.

        ``state_symbols`` are the non-metadata child directories (one per output
        state) in stored order; ``order`` is the argsort that puts them in time
        order (or ``None`` if time is unavailable); ``time`` is the sorted time
        vector (or ``None``).
        """
        key = id(dir_symbol)
        cached = self._state_cache.get(key)
        if cached is not None:
            return cached

        states = [
            sym for name, sym in dir_symbol.children.items()
            if name != "metadata" and sym.type == 0
        ]
        times = []
        for sym in states:
            time_symbol = sym.get(b"time")
            if time_symbol is None:
                times = None
                break
            times.append(time_symbol.read_array())

        order = None
        time_arr = None
        if times is not None and states and len(times) == len(states):
            time_arr = np.concatenate(times)
            if time_arr.shape[0] == len(states):
                # Stable, so that of states of one time the later member's is last: a
                # restart (the next member) writes the state it starts from again, and
                # that time twice made every curve's time not strictly increasing. The
                # last state of each time is kept -- the one the run went on from.
                order = np.argsort(time_arr, kind="stable")
                time_arr = time_arr[order]
                keep = np.append(time_arr[1:] != time_arr[:-1], True)
                if not keep.all():
                    order, time_arr = order[keep], time_arr[keep]
            else:
                time_arr = None

        info = (states, order, time_arr)
        self._state_cache[key] = info
        return info

    def read_first(self, *path) -> np.ndarray:
        """The first state's row of a time-history variable, as a 1-D array.

        For a variable that is the same in every state and is written into
        each of them anyway -- ``elout``'s ``ids`` is the one that matters:
        reading it with :meth:`read` builds an ``(n_states, n_ids)`` array
        over every element the branch carries, to keep one row of it. A
        variable held in the directory's metadata comes back as :meth:`read`
        gives it.
        """
        return self._get_variable(path, first_only=True)

    def end_time(self, *path) -> float | None:
        """The last output time of the branch at *path*, or None if it has none.

        ``read(*path, "time")[-1]`` answers the same, and reads the time of
        every state to get it. Each state's time sits beside that state's
        data, so on a family of large files that is one scattered read per
        state across all of them -- slow from a cold cache or a network drive,
        for a question whose answer is in the last state. This reads the time
        of the last-named state in each file of the family and takes the
        largest: one read per file, whichever way the family numbers its
        states.
        """
        directory = self._get_symbol(self.lsda_root, path)
        cached = self._state_cache.get(id(directory))
        if cached is not None and cached[2] is not None and len(cached[2]):
            return float(cached[2][-1])
        last: dict[str, tuple[str, Symbol]] = {}   # file -> (state, its time)
        for name, state in directory.children.items():
            if name == "metadata" or state.type != 0:
                continue
            time_symbol = state.get(b"time")
            if time_symbol is None:
                continue
            file = getattr(getattr(time_symbol, "file", None), "name", "")
            if file not in last or name > last[file][0]:
                last[file] = (name, time_symbol)
        ends = [time_symbol.read_array() for _name, time_symbol in last.values()]
        ends = [float(end[-1]) for end in ends if len(end)]
        return max(ends) if ends else None

    def _get_variable(self, path, columns=None, first_only=False):
        """Read a variable (metadata or time-history) as a numpy array.

        *columns* narrows a time-history variable to those entity columns as
        each state is read, so the full-width array is never built.
        *first_only* stops after the first state (in time order) and returns
        its row alone (:meth:`read_first`).
        """
        dir_symbol = self._get_symbol(self.lsda_root, path[:-1])
        variable_name = self._str_to_bstr(path[-1])

        # variable stored in the directory's metadata
        if ("metadata" in dir_symbol.children) and (
            variable_name in dir_symbol.get("metadata").children
        ):
            var_symbol = dir_symbol.get("metadata").get(variable_name)
            if var_symbol.type == 1:  # string
                return self._to_string(var_symbol.read())
            return np.array(var_symbol.read_array())

        # time-history variable: one row per state directory
        states, order, time_arr = self._state_info(dir_symbol)

        # "time" is read (and sorted) once while building the state index --
        # return that cached vector instead of re-reading every state.
        if variable_name == b"time" and time_arr is not None:
            return time_arr.copy()

        if not first_only and _coalesce_enabled():
            return self._history_many(dir_symbol, [variable_name], columns)[variable_name]
        return self._history_mapped(dir_symbol, variable_name, columns, first_only)

    def _history_mapped(self, dir_symbol, variable_name, columns, first_only):
        """One time-history variable read state by state through the mmap.

        The original path, kept for :meth:`read_first`, for what
        :meth:`_history_many` cannot take (ragged or odd rows, columns out of
        range -- it raises here exactly as it always did) and as the fallback
        behind ``HBMTOOLBOX_BINOUT_COALESCE=0``.
        """
        states, order, _time_arr = self._state_info(dir_symbol)

        # Iterate states in time order so the stacked result is already sorted
        # and needs no extra full-size reorder copy.
        ordered = (states[i] for i in order) if order is not None else states

        # Once, not once per state. A column selection arrives as a list of
        # ints, and indexing an array with a *list* re-converts it every time:
        # over a couple of hundred states that conversion costs twenty times
        # the gather it is for, and it turned reading a narrow selection into
        # something slower than reading everything.
        if columns is not None:
            columns = np.asarray(columns)
        # A selection that is one ascending run -- a part's elements usually
        # are, being written together -- is taken as a slice: a view of the
        # mapped state, copied once into the result, where an index array is
        # a gather into a copy of its own that is then copied again. Rows too
        # short for the run keep the index array, so a state missing columns
        # still raises the IndexError it always did rather than coming back
        # ragged.
        run = _as_run(columns) if columns is not None else None

        # A state without the variable keeps its row (NaN, see _stack_rows):
        # skipped, every row after it sat against the next state's time. The
        # states after the last one that has it are left off instead -- a
        # channel that stops early lines up as it is, and is told by its
        # length (SolverHealth reads it that way).
        rows = []
        for sym in ordered:
            var_sym = sym.children.get(variable_name)
            if var_sym is None:
                if not first_only:
                    rows.append(None)
                continue
            row = var_sym.read_array()
            if columns is None:
                rows.append(row)
            elif run is not None and row.shape[0] >= run.stop:
                rows.append(row[run])
            else:
                rows.append(row[columns])
            if first_only:
                break

        while rows and rows[-1] is None:
            rows.pop()
        if not rows:
            return np.array([])
        if first_only:
            return np.array(rows[0])       # a copy: the row is a view of the map

        return self._stack_rows(rows, keep_entity_axis=columns is not None)


    def read_many(self, *path, names, columns=None) -> dict[str, np.ndarray]:
        """Several variables of one branch, read together.

        ``{name: binout.read(*path, name, columns=columns)}`` -- each array
        is what :meth:`read` returns, bit for bit -- but the bytes of all the
        requested variables, over all states and all files of the family, are
        located first and then fetched in a few large reads. :meth:`read`
        takes the same route for one variable; this is for the criteria that
        want six or twelve channels of the same branch (the strain
        components, a node's x/y/z) and would otherwise make a pass over
        every state for each.

        Why it matters: through the memory map each state's row is a page
        fault, and on a network drive a fault is a round trip, so the cost
        of a channel is states x latency, paid again per channel and per
        criterion. Here neighbouring rows (closer than
        ``COALESCE_GAP`` bytes) are fetched as one block of at most
        ``COALESCE_BLOCK`` bytes with ``os.pread``. Within a row the selected
        columns are read the same way: columns farther apart than the gap are
        separate ranges (two entities at either end of a 100 000-entity row are
        two small reads, not the row), closer ones one range.

        ``HBMTOOLBOX_BINOUT_COALESCE=0`` in the environment turns this off
        and reads state by state through the map as before.
        """
        names = list(names)
        directory = self._get_symbol(self.lsda_root, path)
        out: dict[str, np.ndarray] = {}
        wanted = []
        for name in dict.fromkeys(names):
            bname = self._str_to_bstr(name)
            metadata = directory.children.get("metadata")
            if (metadata is not None and bname in metadata.children) or bname == b"time":
                out[name] = self._get_variable((*path, name), columns)
            else:
                wanted.append(name)
        if wanted:
            bnames = [self._str_to_bstr(n) for n in wanted]
            if _coalesce_enabled():
                got = self._history_many(directory, bnames, columns)
                for n, b in zip(wanted, bnames, strict=True):
                    out[n] = got[b]
            else:
                for n, b in zip(wanted, bnames, strict=True):
                    out[n] = self._history_mapped(directory, b, columns, False)
        return {n: out[n] for n in names}

    def _history_many(self, dir_symbol, bnames, columns):
        """``{bname: array}`` for time-history variables, by coalesced preads.

        A variable this cannot take with the old semantics intact (no state
        has it, ragged or empty rows, a type that is not numeric, columns
        that are not non-negative integers or reach past a row) goes through
        :meth:`_history_mapped` instead.
        """
        states, order, _t = self._state_info(dir_symbol)
        ordered = [states[i] for i in order] if order is not None else list(states)
        cols = np.asarray(columns) if columns is not None else None
        if cols is not None and (
            cols.ndim != 1 or cols.size == 0 or cols.dtype.kind not in "iu"
            or int(cols.min()) < 0
        ):
            cols = None
            plain = False
        else:
            plain = True
        run = _as_run(cols) if cols is not None else None
        hi = int(cols.max()) + 1 if cols is not None and plain else 0

        result: dict[bytes, np.ndarray] = {}
        plans = {}          # bname -> (syms per row, nrows, dtype, width, start)
        for bname in dict.fromkeys(bnames):
            plan = None
            if plain:
                plan = self._plan_variable(ordered, bname, cols is not None, hi)
            if plan is None:
                result[bname] = self._history_mapped(dir_symbol, bname, columns, False)
            else:
                plans[bname] = plan
        if not plans:
            return result

        # Output arrays and the extents to fill them.
        outs = {}
        extents = []        # (file index, position, nbytes, bname, row, cluster)
        files = []
        file_index = {}
        for bname, (syms, nrows, dtype, length, has_missing) in plans.items():
            size = dtype.itemsize
            if cols is None:
                clusters = [(0, length, None, None)]
            elif run is not None:
                clusters = [(run.start, run.stop - run.start, None, None)]
            else:
                clusters = _column_clusters(cols, size, COALESCE_GAP)
            width = len(cols) if cols is not None else length
            odt = dtype if not has_missing or dtype.kind == "f" else np.dtype(np.float64)
            arr = np.empty((nrows, width), dtype=odt)
            outs[bname] = (arr, clusters)
            for row, sym in enumerate(syms):
                if sym is None:
                    arr[row] = np.nan
                    continue
                f = sym.file
                fi = file_index.get(id(f))
                if fi is None:
                    fi = file_index[id(f)] = len(files)
                    files.append(f)
                base = sym.offset + f.comp2 + len(sym.name)
                for ci, (first, count, _out, _src) in enumerate(clusters):
                    extents.append((fi, base + first * size, count * size, bname, row, ci))

        extents.sort(key=lambda e: (e[0], e[1]))
        n = len(extents)
        blocks = []         # (file index, start, end, first extent, last extent + 1)
        k = 0
        while k < n:
            fi, start = extents[k][0], extents[k][1]
            end = start + extents[k][2]
            j = k + 1
            while j < n and extents[j][0] == fi:
                e_end = extents[j][1] + extents[j][2]
                if extents[j][1] - end > COALESCE_GAP or e_end - start > COALESCE_BLOCK:
                    break
                end = max(end, e_end)
                j += 1
            blocks.append((fi, start, end, k, j))
            k = j

        def fill(block, buf):
            _fi, start, _end, k, j = block
            for _f, pos, _nb, bname, row, ci in extents[k:j]:
                arr, clusters = outs[bname]
                _first, count, out, src = clusters[ci]
                data = np.frombuffer(buf, dtype=plans[bname][2], count=count,
                                     offset=pos - start)
                if out is None:
                    arr[row] = data
                else:
                    arr[row, out] = data[src]

        def fetch(block):
            return _pread_full(files[block[0]], block[1], block[2] - block[1])

        threads = min(COALESCE_THREADS, len(blocks))
        if threads <= 1:
            for block in blocks:
                fill(block, fetch(block))
        else:
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(threads) as pool:
                pending = deque()
                todo = iter(blocks)
                for block in todo:           # fill the window, then slide it
                    pending.append((block, pool.submit(fetch, block)))
                    if len(pending) >= threads:
                        break
                while pending:
                    block, future = pending.popleft()
                    nxt = next(todo, None)
                    if nxt is not None:
                        pending.append((nxt, pool.submit(fetch, nxt)))
                    fill(block, future.result())

        for bname, (arr, _clusters) in outs.items():
            result[bname] = arr if (cols is not None or arr.shape[1] != 1) else arr[:, 0]
        return result

    @staticmethod
    def _plan_variable(ordered, bname, narrowed, column_end):
        """The symbols of one variable in time order, or None if irregular.

        Returns ``(symbols, rows, dtype, length, has_missing)`` where a state
        without the variable has ``None`` and states past the last one that
        has it are dropped, as :meth:`_history_mapped` does. None means the
        old path must decide (it raises, or builds an object array).
        """
        syms = []
        for state in ordered:
            var = state.children.get(bname)
            syms.append(None if var is None else _resolve_link(var))
        while syms and syms[-1] is None:
            syms.pop()
        present = [s for s in syms if s is not None]
        if not present:
            return None
        first = present[0]
        code = _NP_CODE.get(first.type)
        if code is None or first.length <= 0:
            return None
        dtype = np.dtype(first.file.ordercode + code)
        for s in present:
            if (s.type != first.type or s.length != first.length
                    or s.file.ordercode != first.file.ordercode
                    or s.file.fp.closed):
                return None
        if narrowed and column_end > first.length:
            return None
        return syms, len(syms), dtype, first.length, len(present) < len(syms)


    @staticmethod
    def _stack_rows(rows, keep_entity_axis: bool = False):
        """Stack equal-width state rows into a pre-allocated 2-D array.

        Collapses width-1 rows to a 1-D array (one scalar per state), matching
        the historic return shape. Falls back to an object array for the rare
        case of ragged rows.

        *keep_entity_axis* turns the collapse off, and a narrowed read sets it:
        a variable that is one number per state has no entity axis to begin
        with, but a *selection* of one entity does -- it is a column, and
        handing back a scalar per state instead would silently turn a
        criterion evaluated over a single element into one evaluated over a
        time history with no elements in it.

        A ``None`` row is a state without the variable, and comes back as NaN
        (in a float array, whatever the variable's own type).
        """
        present = [r for r in rows if r is not None]
        width = present[0].shape[0]
        dtype = present[0].dtype
        if len(present) < len(rows) and dtype.kind != "f":
            dtype = np.dtype(np.float64)
        if all(r.shape[0] == width for r in present):
            out = np.empty((len(rows), width), dtype=dtype)
            for i, r in enumerate(rows):
                out[i] = np.nan if r is None else r
            return out if keep_entity_axis or width != 1 else out[:, 0]
        return np.array(
            [np.nan if r is None else r[0] if r.shape[0] == 1 else r for r in rows],
            dtype=object,
        )

    def _collect_variables(self, symbol):
        """Collect all variable names across a directory's state/metadata dirs."""
        var_names = set()
        for _, subdir_symbol in symbol.children.items():
            var_names = var_names.union(subdir_symbol.children.keys())
        return self._bstr_to_str(list(var_names))

    def _to_string(self, data_array):
        """Convert a series of one-byte character codes to a string."""
        return bytes(data_array).decode("latin-1")

    def _bstr_to_str(self, arg):
        """Decode bytes to str (recurses into lists/tuples)."""
        if isinstance(arg, (list, tuple)):
            return [self._bstr_to_str(entry) for entry in arg]
        if not isinstance(arg, str):
            return arg.decode("utf-8")
        return arg

    def _str_to_bstr(self, string):
        """Encode a str to bytes."""
        if not isinstance(string, bytes):
            return string.encode("utf-8")
        return string

    def save_hdf5(self, filepath, compression="gzip"):
        """Save the whole binout as an HDF5 file.

        Parameters
        ----------
        filepath : str
            Where to write the HDF5 file.
        compression : str
            Compression filter passed to h5py (see the h5py docs).
        """
        import h5py

        with h5py.File(filepath, "w") as fh:
            self._save_all_variables(fh, compression)

    def _save_all_variables(self, hdf5_grp, compression, *path):
        """Recursively write every variable into the HDF5 group tree."""
        ret = self.read(*path)
        path_str = "/".join(path)

        if isinstance(ret, list):
            if path_str:
                hdf5_grp = hdf5_grp.create_group(path_str)
            for entry in ret:
                self._save_all_variables(hdf5_grp, compression, *(path + (entry,)))
        else:
            if isinstance(ret, str):
                ret = np.array([ret], dtype=np.dtype("S"))
            hdf5_grp.create_dataset(path[-1], data=ret, compression=compression)
