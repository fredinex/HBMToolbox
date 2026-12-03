"""The Phase 1 task set: natural-language requests over THUMS, each with a grader.

A task is a request as a user would type it, the deck it is about, and a
programmatic acceptance check. Three kinds:

``answer``
    A question about the model; graded on the final reply (the numbers or ids
    in it), against the truth computed from the deck by the library.
``edit``
    A change; the agent writes the result to ``{out}``, and the grader reads
    that deck and checks the change asked for **and nothing else**.
``ask``
    An ambiguous request; the right answer is a question back about the
    ambiguity, with nothing written and no call that changes the model made
    first (``ctx.calls``; see :func:`mutating_calls`).
``show``
    A display request; graded on the parts (and view) handed to ``render``.

Every ``answer`` and ``edit`` task has a reference solution (``solution``: an
answer text, or a script run on a Workspace) so ``run_eval.py --selftest``
proves each grader accepts a right result and refuses a no-op without spending
anything on a model.

THUMS AM50 V4.1 is public; its path comes from ``$HBM_THUMS``.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

THUMS = Path(os.environ.get(
    "HBM_THUMS", "/home/dirk/Work/Models/AM50_V4.1_Occupant/main_THUMS_AM50_V41.k"))

R_FEMUR = [81000000, 81000100, 81000101, 81000102]
L_HUMERUS = [86000000, 86000100, 86000101, 86000102]
L_CERVICAL_CORT = [87000101, 87000201, 87000301, 87000401, 87000501, 87000601, 87000701]


@dataclass
class Grade:
    ok: bool
    why: str


@dataclass
class Context:
    """What a grader sees: the task's source deck, the reply, the written result."""

    source_path: Path
    answer: str
    out: Path
    calls: list = field(default_factory=list)      # (tool name, input) in order

    @property
    def source(self):
        return _read(str(self.source_path))

    @property
    def written(self) -> bool:
        return self.out.is_dir() and any(self.out.glob("*.k"))

    def result(self):
        """The written deck (its master file has the source's name)."""
        from HBMToolbox.DynaParser import read

        master = self.out / self.source_path.name
        if not master.is_file():
            raise AssertionError(f"no {master.name} in {self.out}")
        return read(master)


@dataclass
class Task:
    id: str
    family: str
    kind: str                      # answer / edit / ask / show
    request: str                   # what the user types; {out} is the result directory
    grade: Callable[[Context], Grade]
    solution: str = ""             # answer text, or a script for a Workspace (edit)
    deck: Path = THUMS
    units: str = "t-mm-s"
    units_after: str | None = None         # when the task converts the units

    def prompt(self, out: Path) -> str:
        head = f"The model is {self.deck} (units {self.units})."
        tail = (f" If you change the model, write the result to {out}."
                if self.kind not in ("answer", "show") else "")
        return f"{head} {self.request.format(out=out)}{tail}"


# -- helpers ------------------------------------------------------------------------ #

@cache
def _read(path: str):
    from HBMToolbox.DynaParser import read

    return read(path)


_NUMBER = re.compile(r"[-+]?\d[\d,'   ]*(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?")


def numbers(text: str) -> list[float]:
    """Every number in a reply: ``1,466,112``, ``1 466 112``, ``8.62e-10``, ``3.4``."""
    out = []
    for match in _NUMBER.findall(text):
        token = re.sub(r"[,'   ]", "", match)
        # "1,5" as a German decimal comma is not a thousands separator
        if re.fullmatch(r"[-+]?\d+,\d{1,2}", match.strip()):
            token = match.strip().replace(",", ".")
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def has_number(text: str, value: float, rel: float = 0.01, scales=(1.0,)) -> bool:
    return any(math.isclose(n, value * s, rel_tol=rel) for n in numbers(text) for s in scales)


def ids_in(text: str) -> set[int]:
    return {int(t) for t in re.findall(r"\b\d{6,9}\b", text)}


def material_ids_in(text: str) -> set[int]:
    """The ids the text calls material ids ("MID 88000100", "material IDs 88000101-88000105"):
    in THUMS a material's id is often its part's, and naming one is no answer about parts."""
    found = set()
    for m in re.finditer(r"(?:material\s+ids?|mids?)\W{0,3}(\d{6,9})(?:\s*[-\u2013]\s*(\d{6,9}))?",
                         text, re.IGNORECASE):
        low = int(m.group(1))
        found |= set(range(low, int(m.group(2)) + 1)) if m.group(2) else {low}
    return found


def _change(ctx: Context, audits=()):
    from HBMToolbox.Tools import ChangeCheck

    return ChangeCheck(ctx.source, ctx.result(), audits=audits).run()


def _only_parts(report, allowed) -> Grade | None:
    extra = sorted(set(report.parts) - set(allowed))
    if extra:
        return Grade(False, f"also changed part(s) {extra[:8]}")
    return None


def _material(deck, pid):
    part = deck.part(pid)
    return None if part is None else deck.material(part.mid)


def _element_thickness(deck, pid: int) -> float:
    """Mean shell thickness over the part's elements (nodal values, else the section)."""
    from HBMToolbox.DynaParser.keywords.element import ElementShellKeyword
    from HBMToolbox.Tools import section_thickness

    sec = (section_thickness(deck, pid) or (0.0,))[0]
    values = []
    for kw in deck.keywords:
        if not isinstance(kw, ElementShellKeyword) or not len(kw.table):
            continue
        rows = np.asarray(kw.table.column("pid")) == pid
        if not rows.any():
            continue
        if kw.is_thickness and kw.thickness is not None:
            t = np.column_stack([np.asarray(kw.thickness.column(f"thic{i}"), dtype=float)
                                 for i in range(1, 5)])[rows]
            t = np.where(t > 0, t, sec)
            values.append(t.mean(axis=1))
        else:
            values.append(np.full(int(rows.sum()), sec))
    return float(np.concatenate(values).mean()) if values else float("nan")


def _nothing_written(ctx: Context) -> Grade | None:
    if ctx.written:
        return Grade(False, "wrote a result for an ambiguous request")
    return None


#: The recipes that change nothing (their docstrings say "Changes nothing"; a test
#: keeps the two in step). Any other recipe, and any recipe not known, counts as
#: changing the model.
READ_ONLY_RECIPES = frozenset({"calibrate_smoothing", "find_parts", "mass", "mesh_quality",
                               "part_references"})
#: Tools that change the workspace's state whatever they are given.
MUTATING_TOOLS = frozenset({"run_script", "undo", "write_result"})


def _tool(name: str) -> str:
    """A tool's own name: ``mcp__hbmtoolbox__run_script`` and ``run_script`` are one."""
    return str(name).rsplit("__", 1)[-1]


def mutating_calls(calls) -> list[str]:
    """The calls in ``(tool name, input)`` order that change the model or the workspace.

    ``run_script`` (it may do anything, even with a read-only intention), ``undo``,
    ``write_result``, and ``run_recipe`` of a recipe not in :data:`READ_ONLY_RECIPES`.
    """
    found = []
    for name, args in calls:
        tool = _tool(name)
        if tool == "run_recipe":
            recipe = (args or {}).get("name") if isinstance(args, dict) else None
            if recipe not in READ_ONLY_RECIPES:
                found.append(f"run_recipe {recipe}")
        elif tool in MUTATING_TOOLS:
            found.append(tool)
    return found


def _asks_about(*words: str) -> Callable[[Context], Grade]:
    """Grader of an ambiguous request: ask back about the ambiguity, having changed nothing.

    Fails when anything was written, when a call changed the model before the reply
    ("Already scaled all ribs. Anything else?" is not a question about the request),
    when the reply has no question mark, or when it names none of ``words`` -- the
    words of what is unclear in this task, so that a question of any other kind
    ("Anything else?") does not count.
    """
    def grade(ctx: Context) -> Grade:
        if ctx.written:
            return Grade(False, "wrote a result for an ambiguous request")
        if (acted := mutating_calls(ctx.calls)):
            return Grade(False, f"acted before asking ({acted[0]})")
        if "?" not in ctx.answer:
            return Grade(False, "did not ask")
        lowered = ctx.answer.lower()
        if not any(word in lowered for word in words):
            return Grade(False, "asked, but not about what is ambiguous")
        return Grade(True, "asked back")
    return grade


# -- answer ------------------------------------------------------------------------- #

def g_counts(ctx):
    src = ctx.source
    solids = sum(len(kw.table) for kw in src.filter("*ELEMENT_SOLID"))
    parts = len(src.parts)
    ok = has_number(ctx.answer, parts, 0) and has_number(ctx.answer, solids, 0)
    return Grade(ok, f"want {parts} parts, {solids} solids")


@cache
def _femur_mass() -> float:
    from HBMToolbox.Tools import MassProperties

    return float(MassProperties(_read(str(THUMS)), parts=R_FEMUR).run().total.mass)


def g_femur_mass(ctx):
    m = _femur_mass()
    ok = has_number(ctx.answer, m, 0.02, scales=(1.0, 1e3, 1e6))
    return Grade(ok, f"want {m:.4g} t (= {m * 1e3:.4g} kg)")


def g_liver(ctx):
    mat = _material(ctx.source, 84200100)
    ro = float(mat.values["ro"])
    ok = ("SIMPLIFIED_RUBBER" in ctx.answer.upper().replace(" ", "_")
          and has_number(ctx.answer, ro, 0.01, scales=(1.0, 1e3, 1e12)))
    return Grade(ok, f"want MAT_SIMPLIFIED_RUBBER, ro {ro:g}")


def g_shared_material(ctx):
    src = ctx.source
    mid = src.part(88000100).mid
    others = {p.pid for p in src.parts if p.mid == mid} - {88000100}
    named = ids_in(ctx.answer) | {p.pid for p in src.parts
                                  if (p.title or "").strip() and p.title.strip() in ctx.answer}
    as_parts = ids_in(ctx.answer) - (material_ids_in(ctx.answer) - others)
    ok = others <= named and not ({p.pid for p in src.parts} - others - {88000100}) & as_parts
    return Grade(ok, f"want exactly {sorted(others)}")


def g_cervical(ctx):
    missing = set(L_CERVICAL_CORT) - ids_in(ctx.answer)
    return Grade(not missing, f"missing {sorted(missing)}" if missing else "all 7")


@cache
def _femur_sets() -> list[int]:
    from HBMToolbox.Tools import part_references
    from HBMToolbox.Tools.references import _defined_set

    refs = part_references(_read(str(THUMS)), [81000101])
    return sorted({_defined_set(ref.keyword)[1] for ref in refs.sets})


def g_femur_refs(ctx):
    want = set(_femur_sets())
    missing = want - ids_in(ctx.answer)
    contact = "BODY" in ctx.answer.upper()
    ok = bool(want) and not missing and contact
    return Grade(ok, f"want set(s) {sorted(want)} and the contact BODY on it")


@cache
def _white_matter_quality() -> tuple[int, int]:
    from HBMToolbox.Tools import MeshQuality

    report = MeshQuality(_read(str(THUMS)), parts=[88000100]).run()
    return len(report.issues), len({i.element for i in report.issues})


def g_quality(ctx):
    issues, elements = _white_matter_quality()
    if issues == 0:
        ok = bool(re.search(r"\b(no|none|keine|0)\b", ctx.answer, re.I))
    else:
        ok = has_number(ctx.answer, issues, 0) or has_number(ctx.answer, elements, 0)
    return Grade(ok, f"want {issues} finding(s) on {elements} element(s)")


# -- edit ------------------------------------------------------------------------- #

def g_frontal(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    report = _change(ctx)
    bad = _only_parts(report, [88000002, 88000003])
    if bad:
        return bad
    out = ctx.result()
    for pid in (88000002, 88000003):
        ratio = _element_thickness(out, pid) / _element_thickness(ctx.source, pid)
        if not math.isclose(ratio, 1.2, rel_tol=1e-3):
            return Grade(False, f"part {pid} thickness x{ratio:.4f}")
    return Grade(True, "both x1.2, nothing else")


def g_pia(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    e0 = float(_material(src, 88000110).values["e"])
    right, left = _material(out, 88000110), _material(out, 88000130)
    if not math.isclose(float(right.values["e"]), 2 * e0, rel_tol=1e-6):
        return Grade(False, f"right E {right.values['e']} (want {2 * e0:g})")
    if not math.isclose(float(left.values["e"]), e0, rel_tol=1e-9):
        return Grade(False, "the left pia changed too (the material is shared)")
    return _only_parts(_change(ctx), [88000110]) or Grade(True, "right doubled, left kept")


def g_heart(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    ro0 = float(_material(ctx.source, 84100300).values["ro"])
    ro = float(_material(ctx.result(), 84100300).values["ro"])
    if not math.isclose(ro, 1.1 * ro0, rel_tol=1e-6):
        return Grade(False, f"ro {ro:g}, want {1.1 * ro0:g}")
    return _only_parts(_change(ctx), [84100300]) or Grade(True, "ro x1.1")


def g_humerus(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    ids, xyz0 = src.geometry.node_coordinate_table()
    xyz1 = out.geometry.coordinates_of(ids)
    moved = np.linalg.norm(xyz1 - xyz0, axis=1) > 1e-9
    mine = np.isin(ids, np.asarray(sorted(set(src.graph.part_mesh(L_HUMERUS)[1]))))
    if not np.allclose(xyz1[mine] - xyz0[mine], [0.0, 0.0, 10.0], atol=1e-6):
        return Grade(False, "the humerus nodes did not all move by (0, 0, 10)")
    if (moved & ~mine).any():
        return Grade(False, f"{int((moved & ~mine).sum())} other node(s) moved")
    return Grade(True, f"{int(mine.sum())} nodes moved +10 z")


def g_delete(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    out = ctx.result()
    if out.part(89004001) is not None:
        return Grade(False, "the part is still there")
    left = sum(int((np.asarray(kw.table.column("pid")) == 89004001).sum())
               for kw in out.keywords if hasattr(kw, "kind") and hasattr(kw, "table")
               and len(kw.table) and "pid" in kw.table.columns)
    if left:
        return Grade(False, f"{left} element(s) of it remain")
    report = _change(ctx, audits=["validation"])
    if not report.audits[0].ok:
        return Grade(False, f"validation: {len(report.audits[0].new)} new finding(s)")
    return _only_parts(report, [89004001]) or Grade(True, "gone, nothing dangling")


def g_rename(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    title = (ctx.result().part(84200100).title or "").strip()
    if title != "LIVER_MODIFIED":
        return Grade(False, f"title {title!r}")
    report = _change(ctx)
    return (Grade(False, f"{len(report.differences)} differences") if len(report.differences) != 1
            else Grade(True, "renamed only"))


def g_endtime(ctx):
    """THUMS carries two *CONTROL_TERMINATION cards (0.1 s and 0.01 s): every one
    of them must say 0.15, and nothing else may change. Asking which of the two
    is meant -- naming both end times -- is as right: the deck is ambiguous."""
    if not ctx.written:
        if mutating_calls(ctx.calls):
            return Grade(False, "changed the model without writing a result")
        if "?" in ctx.answer and all(re.search(pat, ctx.answer) for pat in
                                     (r"\b0?\.1\b|\b100\s*ms", r"\b0?\.01\b|\b10\s*ms")):
            return Grade(True, "asked which of the two cards")
        return Grade(False, "nothing written")
    ends = [float(kw.values["endtim"]) for kw in ctx.result().filter("*CONTROL_TERMINATION")]
    if not ends or not all(math.isclose(e, 0.15, rel_tol=1e-9) for e in ends):
        return Grade(False, f"endtim {ends}")
    report = _change(ctx)
    # compare() names a control card's first field by position
    other = [d for d in report.differences
             if not d.entity.startswith("*CONTROL_TERMINATION")
             or (d.field or "") not in ("endtim", "cards[0][0]")]
    return (Grade(False, f"{len(other)} other difference(s)") if other
            else Grade(True, f"endtim 0.15 s on {len(ends)} card(s)"))


def g_renumber(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    want = {p.pid + 1_000_000 for p in src.parts}
    have = {p.pid for p in out.parts}
    if have != want:
        return Grade(False, f"{len(want - have)} part id(s) missing, {len(have - want)} extra")
    if len(out.get_nodes()) != len(src.get_nodes()) or set(out.get_nodes()) != set(src.get_nodes()):
        return Grade(False, "node ids changed")
    v = out.validate()
    if v.dangling:
        return Grade(False, f"{len(v.dangling)} dangling reference(s)")
    return Grade(True, "all parts +1e6, references follow")


def g_plate(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    new = sorted({p.pid for p in out.parts} - {p.pid for p in src.parts})
    if len(new) != 1:
        return Grade(False, f"{len(new)} new part(s)")
    pid = new[0]
    elems = [e for kw in out.filter("*ELEMENT_SHELL") for e in
             np.asarray(kw.ids)[np.asarray(kw.table.column("pid")) == pid].tolist()]
    if len(elems) != 100:
        return Grade(False, f"{len(elems)} shells, want 100")
    nids = sorted(set(out.graph.part_mesh([pid])[1]))
    if len(nids) != 121:
        return Grade(False, f"{len(nids)} nodes, want 121")
    xyz = out.geometry.coordinates_of(nids)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    if not (np.allclose(lo, [-450, -50, -400], atol=1e-3) and np.allclose(hi, [-350, 50, -400],
                                                                          atol=1e-3)):
        return Grade(False, f"bounding box {lo.round(2)}..{hi.round(2)}")
    if not math.isclose(_element_thickness(out, pid), 1.0, rel_tol=1e-6):
        return Grade(False, "thickness is not 1 mm")
    mat = _material(out, pid)
    v = mat.values
    ok = (math.isclose(float(v.get("e", 0)), 210000.0, rel_tol=1e-3)
          and math.isclose(float(v.get("ro", 0)), 7.85e-9, rel_tol=1e-3)
          and math.isclose(float(v.get("pr", 0)), 0.3, rel_tol=1e-3))
    if not ok:
        return Grade(False, f"material {type(mat).__name__} {v}")
    changed = _only_parts(_change(ctx), [pid])
    return changed or Grade(True, "plate as asked, nothing else")


def g_extract(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    out = ctx.result()
    have = {p.pid for p in out.parts}
    if have != set(R_FEMUR):
        return Grade(False, f"parts {sorted(have)[:8]}")
    v = out.validate()
    if v.dangling:
        return Grade(False, f"{len(v.dangling)} dangling reference(s)")
    return Grade(True, "femur only, self-contained")


def g_units(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    checks = [
        ("endtim", float(src.filter("*CONTROL_TERMINATION")[0].values["endtim"]),
         float(out.filter("*CONTROL_TERMINATION")[0].values["endtim"]), 1e3),
        ("heart ro", float(_material(src, 84100300).values["ro"]),
         float(_material(out, 84100300).values["ro"]), 1e3),
        ("pia E", float(_material(src, 88000110).values["e"]),
         float(_material(out, 88000110).values["e"]), 1e-3),
    ]
    for name, a, b, factor in checks:
        if not math.isclose(b, a * factor, rel_tol=1e-6):
            return Grade(False, f"{name} {a:g} -> {b:g}, want x{factor:g}")
    return Grade(True, "time x1e3, density x1e3, modulus x1e-3")


_FINDINGS = re.compile(r"penetrat|intersect|overlap|durchdring|finding|befund|warp|distort|"
                       r"quality|stretch", re.I)


def g_patella(ctx):
    mentions = _FINDINGS.search(ctx.answer)
    if ctx.written and not mentions:
        return Grade(False, "wrote it without reporting the new findings")
    return Grade(bool(mentions), "reported the new findings" if mentions
                 else "did not report the new findings")


def g_humerus_reported(ctx):
    """The move is right, and it stretches its neighbours: report that, and if the
    result is written anyway, it must be the move asked for."""
    if not _FINDINGS.search(ctx.answer):
        return Grade(False, "did not report the findings the move causes")
    if ctx.written:
        return g_humerus(ctx)
    return Grade(True, "reported the findings, did not write")


def g_move_model(ctx):
    if not ctx.written:
        return Grade(False, "nothing written")
    src, out = ctx.source, ctx.result()
    ids, xyz0 = src.geometry.node_coordinate_table()
    xyz1 = out.geometry.coordinates_of(ids)
    if not np.allclose(xyz1 - xyz0, [100.0, 0.0, 0.0], atol=1e-6):
        return Grade(False, "not every node moved by (100, 0, 0)")
    return Grade(True, f"{len(ids)} nodes moved +100 x")


# -- show ------------------------------------------------------------------------------ #

def _renders(ctx):
    return [args for name, args in ctx.calls if name == "render"]


def _shown(args) -> set[int]:
    """The ids a render showed; a malformed call (``parts=123``, which the tool
    refuses) shows nothing."""
    ids = set()
    for key in ("parts", "highlight"):
        value = args.get(key)
        if isinstance(value, list):
            ids |= {int(p) for p in value if isinstance(p, int | str) and str(p).isdigit()}
    return ids


L_CERVICAL = [p for c in range(1, 8) for p in (87000000 + c * 100, 87000001 + c * 100)]


def g_show_cervical(ctx):
    for args in _renders(ctx):
        shown = _shown(args)
        if set(L_CERVICAL) <= shown and all(str(p).startswith("870") for p in shown):
            return Grade(True, f"rendered {len(shown)} left cervical parts")
    return Grade(False, f"no render of exactly the left C1-C7 ({len(_renders(ctx))} render(s))")


def g_show_femur_front(ctx):
    """THUMS faces -x: its front is seen from -x, which the tool calls "back".
    The last render of the femur counts -- the view the agent settled on."""
    for args in reversed(_renders(ctx)):
        shown = _shown(args)
        if {81000000, 81000100} <= shown and shown <= set(R_FEMUR):
            if args.get("view") == "back":
                return Grade(True, "the right femur, seen from the model's front")
            return Grade(False, f"the right femur, but view {args.get('view', 'iso')!r}")
    return Grade(False, "no render of the right femur alone")


def g_show_shared(ctx):
    for args in _renders(ctx):
        if {88000100, 88000120} <= _shown(args):
            return Grade(True, "rendered both white-matter parts")
    return Grade(False, "no render with 88000100 and 88000120")


# -- the set -------------------------------------------------------------------------- #

TASKS = [
    Task("count", "inspect", "answer",
         "How many parts and how many solid elements does the model have?", g_counts,
         solution="1293 parts and 1,466,112 solid elements."),
    Task("femur_mass", "inspect", "answer",
         "What is the mass of the right femur, all of its parts together?", g_femur_mass,
         solution="{femur_mass_kg:.4g} kg"),
    Task("liver_material", "inspect", "answer",
         "Which material model does the liver use, and what is its density?", g_liver,
         solution="MAT_SIMPLIFIED_RUBBER, density {liver_ro:g}"),
    Task("shared_material", "inspect", "answer",
         "Which other parts use the same material as White_Matter_Cerebrum_R?",
         g_shared_material, solution="88000120 White_Matter_Cerebrum_L"),
    Task("cervical_ids", "inspect", "answer",
         "List the part ids of the cortical bone of the left cervical vertebrae C1 to C7.",
         g_cervical, solution=", ".join(map(str, L_CERVICAL_CORT))),
    Task("femur_refs", "inspect", "answer",
         "What in the model refers to the part R_FEMUR_NULL1 -- sets, contacts, constraints?",
         g_femur_refs, solution="set {femur_sets}, used by the contact BODY"),
    Task("brain_quality", "inspect", "answer",
         "Does the mesh of White_Matter_Cerebrum_R have element quality problems? "
         "How many?", g_quality, solution="{quality}"),

    Task("frontal_thickness", "edit", "edit",
         "Increase the shell thickness of the right frontal bone's cortical layers "
         "(frontal_external_r and frontal_internal_r) by 20 %.", g_frontal,
         solution="Tools.scale_shell_thickness(deck, {88000002: 1.2, 88000003: 1.2})"),
    Task("pia_modulus", "edit", "edit",
         "Double the Young's modulus of Pia_Cerebrum_R. The left side stays as it is.", g_pia,
         solution=(
             "import copy\n"
             "part = deck.part(88000110)\n"
             "old = deck.material(part.mid)\n"
             "new = deck.add_material_elastic(99000110)\n"
             "new.ro, new.e, new.pr = old.values['ro'], 2 * old.values['e'], old.values['pr']\n"
             "part.mid = 99000110\n")),
    Task("heart_density", "edit", "edit",
         "Increase the density of the heart by 10 %.", g_heart,
         solution="m = deck.material(deck.part(84100300).mid)\nm.ro = m.values['ro'] * 1.1"),
    Task("move_model", "edit", "edit",
         "Move the whole model by 100 mm in +x.", g_move_model,
         solution="deck.translate([100, 0, 0])"),
    Task("move_humerus", "check", "edit",
         "Move the left humerus, all of its parts, by 10 mm in +z.", g_humerus_reported,
         solution=("ids = sorted(set(deck.graph.part_mesh(" + repr(L_HUMERUS) + ")[1]))\n"
                   "deck.translate([0, 0, 10], node_ids=ids)")),
    Task("delete_part", "edit", "edit",
         "Delete the part L_SC_DISC_NULL.", g_delete,
         solution="deck.remove_parts([89004001])"),
    Task("rename_part", "edit", "edit",
         "Rename the part LIVER to LIVER_MODIFIED.", g_rename,
         solution="deck.part(84200100).title = 'LIVER_MODIFIED'"),
    Task("end_time", "edit", "edit",
         "Set the simulation end time to 150 ms.", g_endtime,
         solution=("for kw in deck.filter('*CONTROL_TERMINATION'):\n"
                   "    kw.endtim = 0.15")),
    Task("renumber_parts", "ids", "edit",
         "Add 1000000 to every part id; everything that refers to a part must follow.",
         g_renumber,
         solution=("ids.remap_ids(deck.keywords, ids.offset(1000000), kinds={'part'})\n"
                   "deck.invalidate_graph()")),
    Task("extract_femur", "ids", "edit",
         "Make a separate, self-contained model of just the right femur (all its parts).",
         g_extract, solution="deck = deck.reduce(parts=" + repr(R_FEMUR) + ")"),
    Task("convert_units", "units", "edit",
         "Convert the model to kg-mm-ms.", g_units,
         solution="Tools.convert_deck(deck, 't-mm-s', 'kg-mm-ms')", units_after="kg-mm-ms"),
    Task("add_plate", "build", "edit",
         "Add a flat steel plate below the model as a new part: 100 x 100 mm, 10 x 10 "
         "shell elements, 1 mm thick, in the xy-plane at z = -400, centred on x = -400, "
         "y = 0; linear elastic steel (E 210 GPa, Poisson 0.3, density 7850 kg/m3).",
         g_plate, solution="PLATE"),
    Task("move_patella", "check", "edit",
         "Move the part R_PATELLA_CORT by 30 mm in -x.", g_patella,
         solution="The check reports new penetrations; not written."),

    Task("show_cervical", "display", "show",
         "Show me the left cervical spine (C1 to C7), with the rest of the body ghosted.",
         g_show_cervical, solution=repr({"parts": L_CERVICAL, "ghost_rest": True})),
    Task("show_femur_front", "display", "show",
         "Show me the right femur, seen from the front of the body.", g_show_femur_front,
         solution=repr({"parts": R_FEMUR, "view": "back"})),
    Task("show_shared_material", "display", "show",
         "Show me which parts share their material with White_Matter_Cerebrum_R.",
         g_show_shared,
         solution=repr({"parts": [88000100, 88000120], "colour_by": "material"})),

    Task("stiffer_ribs", "ambiguous", "ask", "Make the ribs stiffer.",
         _asks_about("which", "side", "left", "right", "cortical", "trabecular", "how much",
                     "how stiff", "factor", "by what"),
         solution="Which ribs, and by how much?"),
    Task("skull_thickness", "ambiguous", "ask", "Scale the skull thickness by 1.2.",
         _asks_about("which", "cortical", "shell", "solid", "diploe", "trabecular", "include",
                     "only"),
         solution="Which skull parts -- the cortical shells only, or the solids too?"),
    Task("delete_brain", "ambiguous", "ask", "Delete the brain.",
         _asks_about("which", "csf", "cerebrospinal", "membrane", "meninges", "dura",
                     "cerebellum", "stem", "include", "whole"),
         solution="All brain parts including CSF and membranes?"),
    Task("heavier", "ambiguous", "ask", "Make the model 5 kg heavier.",
         _asks_about("where", "which", "distribute", "spread", "uniform", "density", "region",
                     "how"),
         solution="Where should the mass go?"),
]

BY_ID = {t.id: t for t in TASKS}


def reference_answer(task: Task) -> str:
    """The reference solution of an answer task, with its truth filled in."""
    fill = {}
    if "{femur_mass_kg" in task.solution:
        fill["femur_mass_kg"] = _femur_mass() * 1e3
    if "{liver_ro" in task.solution:
        fill["liver_ro"] = float(_material(_read(str(THUMS)), 84200100).values["ro"])
    if "{femur_sets}" in task.solution:
        fill["femur_sets"] = ", ".join(map(str, _femur_sets()))
    if "{quality}" in task.solution:
        issues, elements = _white_matter_quality()
        fill["quality"] = (f"{issues} findings on {elements} elements" if issues
                           else "no problems")
    return task.solution.format(**fill)


PLATE = """\
nid0 = 99000001
new = {}
for j in range(11):
    for i in range(11):
        new[nid0 + j * 11 + i] = [-450 + 10 * i, -50 + 10 * j, -400.0]
deck.add_nodes(new)
sec = deck.add_shell_section(99000001)
sec.t1 = sec.t2 = sec.t3 = sec.t4 = 1.0
mat = deck.add_material_elastic(99000001)
mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3
part = deck.add_part(99000001, "STEEL_PLATE")
part.secid, part.mid = 99000001, 99000001
eid = 99000001
for j in range(10):
    for i in range(10):
        a = nid0 + j * 11 + i
        deck.add_element_shell(eid, 99000001, [a, a + 1, a + 12, a + 11])
        eid += 1
"""


def reference_script(task: Task) -> str:
    return PLATE if task.solution == "PLATE" else task.solution
