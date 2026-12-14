"""HBMToolbox.Tools.sensors -- a deck's sensor network, in words, and checks on it.

``*SENSOR_*`` keywords form a chain: sensors measure (or combine other sensors),
switches compare a sensor with a threshold (or combine other switches by AND /
OR), and a control turns something on and off by a stack of switches.
:func:`read_sensor_network` reads that chain from a deck into plain data;
:meth:`SensorNetwork.text` writes it as one reads it::

    control 10: CONTACT 5, on at start; switch 103 = (11 or 12 or 13) and (14 or 15)

and :class:`SensorCheck` finds what is wrong with it (:class:`SensorReport`).

Typical use::

    from HBMToolbox import DynaParser
    from HBMToolbox.Tools.sensors import SensorCheck, read_sensor_network

    deck = DynaParser.read("model.k")
    network = read_sensor_network(deck)
    print(network.text())
    report = SensorCheck(deck).run()
    if not report.ok:
        print(report.summary())

A switch list is read left to right as the manual's boolean rule says (``and`` =
multiplication, ``or`` = addition, a positive id ANDs it with what came before,
a negative one ORs it); the text parenthesizes where the operator changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..DynaParser.keywords.define import DefineCurveFunctionKeyword
from ..DynaParser.keywords.sensor import (
    CALC_FUNCTIONS,
    SWITCH_LOGICS,
    SensorControlKeyword,
    SensorDefineCalcMathKeyword,
    SensorDefineElementKeyword,
    SensorDefineForceKeyword,
    SensorDefineFunctionKeyword,
    SensorDefineMiscKeyword,
    SensorDefineNodeKeyword,
    SensorSwitchCalcLogicKeyword,
    SensorSwitchKeyword,
)
from ..DynaParser.model import ids
from .report import CheckReport

__all__ = ["SensorInfo", "SwitchInfo", "ControlInfo", "SensorNetwork",
           "read_sensor_network", "SensorIssue", "SensorReport", "SensorCheck"]

_COMBINERS = (SensorDefineCalcMathKeyword, SensorDefineFunctionKeyword)
_KINDS = {
    SensorDefineNodeKeyword: "NODE", SensorDefineElementKeyword: "ELEMENT",
    SensorDefineForceKeyword: "FORCE", SensorDefineMiscKeyword: "MISC",
    SensorDefineCalcMathKeyword: "CALC-MATH", SensorDefineFunctionKeyword: "FUNCTION",
}


# ---------------------------------------------------------------------------
# The network as data
# ---------------------------------------------------------------------------
@dataclass
class SensorInfo:
    """One ``*SENSOR_DEFINE_*``: what it measures, or which sensors it combines."""

    id: int
    #: ``NODE``, ``ELEMENT``, ``FORCE``, ``MISC``, ``CALC-MATH`` or ``FUNCTION``.
    kind: str
    keyword: object = field(repr=False, compare=False)
    #: What it measures, in a line (``"NODE 5 ACC"``, ``"CONTACT 3 force X"``).
    watches: str = ""
    #: The sensors it combines (``CALC-MATH`` and ``FUNCTION``), in order; the
    #: sign of a ``CALC-MATH`` input (divide / subtract) is kept.
    inputs: tuple[int, ...] = ()
    #: ``CALC`` of a ``CALC-MATH``; the function id of a ``FUNCTION``.
    calc: str | None = None
    function: int | None = None
    #: The node or element set a ``_SET`` sensor reports one value per member of
    #: (``(kind, id)``), or ``None``: no set, or one value (``SETOPT``).
    list_of: tuple[str, int] | None = None

    @property
    def combined(self) -> bool:
        return self.kind in ("CALC-MATH", "FUNCTION")

    def __str__(self) -> str:
        if self.kind == "CALC-MATH":
            return f"sensor {self.id}: {self.calc} of sensors " + ", ".join(map(str, self.inputs))
        if self.kind == "FUNCTION":
            return (f"sensor {self.id}: function {self.function} of sensors "
                    + ", ".join(map(str, self.inputs)))
        return f"sensor {self.id}: {self.watches}"


@dataclass
class SwitchInfo:
    """A ``*SENSOR_SWITCH`` (``kind`` ``"SWITCH"``) or ``*SENSOR_SWITCH_CALC-LOGIC``
    (``"LOGIC"``)."""

    id: int
    kind: str
    keyword: object = field(repr=False, compare=False)
    #: ``SWITCH``: the sensor, the comparison and the threshold.
    sensor: int | None = None
    logic: str | None = None
    value: float | None = None
    #: ``LOGIC``: the switches combined, signed as written (positive AND,
    #: negative OR), in order.
    terms: tuple[int, ...] = ()

    def __str__(self) -> str:
        if self.kind == "SWITCH":
            op = {"GT": ">", "LT": "<"}.get(self.logic or "", self.logic or "?")
            return f"switch {self.id}: sensor {self.sensor} {op} {self.value}"
        return f"switch {self.id}: " + " ".join(map(str, self.terms))


@dataclass
class ControlInfo:
    """One ``*SENSOR_CONTROL``: what is turned on and off, and by which switches."""

    id: int
    keyword: object = field(repr=False, compare=False)
    type: str = ""
    #: The id of the controlled entity (``None``: ``FUNCTION`` / ``EM``, or blank).
    target: int | None = None
    #: The element type of an ``ELESET``.
    estyp: str | None = None
    #: ``True`` for ``ON``, ``False`` for ``OFF``, ``None`` when blank or other.
    initial: bool | None = None
    nrep: int = 0
    #: The switch ids in the order they take over (blank and zero ones left out).
    switches: tuple[int, ...] = ()

    @property
    def target_text(self) -> str:
        """``"CONTACT 5"``, ``"ELESET SHELL 7"``, ``"FUNCTION"``."""
        parts = [self.type or "?"]
        if self.type == "FUNCTION":
            return f"FUNCTION (off value {self.target})" if self.target else "FUNCTION"
        if self.estyp:
            parts.append(self.estyp)
        if self.target:
            parts.append(str(self.target))
        return " ".join(parts)


@dataclass
class SensorNetwork:
    """The sensors, switches and controls of a deck, by id."""

    sensors: dict[int, SensorInfo] = field(default_factory=dict)
    switches: dict[int, SwitchInfo] = field(default_factory=dict)
    controls: dict[int, ControlInfo] = field(default_factory=dict)
    #: Ids defined more than once: ``{("sensor", 5): [keyword, keyword]}``.
    duplicates: dict[tuple[str, int], list] = field(default_factory=dict)

    # -- switches ----------------------------------------------------------
    def expression(self, switch: int, _seen: tuple[int, ...] = ()) -> str:
        """Switch ``switch`` as a boolean expression of its basic switches.

        ``"(11 or 12 or 13) and (14 or 15)"`` for the manual's example; a
        ``*SENSOR_SWITCH`` (or an id the deck does not define, or a cycle) stays
        as its id.
        """
        info = self.switches.get(switch)
        if info is None or info.kind != "LOGIC" or switch in _seen or not info.terms:
            return str(switch)
        acc, last = "", None
        for index, term in enumerate(info.terms):
            text = self.expression(abs(term), (*_seen, switch))
            if any(f" {word} " in text for word in ("and", "or")) and len(info.terms) > 1:
                text = f"({text})"
            if index == 0:
                acc = text
                continue
            op = "and" if term > 0 else "or"
            if last is not None and op != last:
                acc = f"({acc})"
            acc = f"{acc} {op} {text}"
            last = op
        return acc

    def switch_sensors(self, switch: int) -> list[int]:
        """The sensors that decide ``switch``: through its logic down to the
        ``*SENSOR_SWITCH`` keywords, and theirs (ids the deck does not define
        are left out)."""
        out: list[int] = []
        for basic in self.basic_switches(switch):
            sensor = self.switches[basic].sensor
            if sensor is not None and sensor not in out:
                out.append(sensor)
        return out

    def basic_switches(self, switch: int) -> list[int]:
        """The ``*SENSOR_SWITCH`` ids ``switch`` is made of (itself if it is one)."""
        out: list[int] = []
        stack = [switch]
        seen: set[int] = set()
        while stack:
            current = stack.pop(0)
            info = self.switches.get(current)
            if info is None or current in seen:
                continue
            seen.add(current)
            if info.kind == "SWITCH":
                out.append(current)
            else:
                stack = [abs(t) for t in info.terms] + stack
        return out

    # -- sensors -----------------------------------------------------------
    def sources(self, sensor: int) -> list[int]:
        """The sensors that measure what ``sensor`` is made of: through
        ``CALC-MATH`` and ``FUNCTION`` down to the ``DEFINE_NODE`` / ``ELEMENT`` /
        ``FORCE`` / ``MISC`` sensors (itself if it is one)."""
        out: list[int] = []
        stack = [sensor]
        seen: set[int] = set()
        while stack:
            current = stack.pop(0)
            info = self.sensors.get(current)
            if info is None or current in seen:
                continue
            seen.add(current)
            if info.combined:
                stack = [abs(i) for i in info.inputs] + stack
            else:
                out.append(current)
        return out

    def describe_sensor(self, sensor: int) -> str:
        """``"sensor 104: SQRTSQRE of sensors 91, 92, 93 (NODE ..., ...)"``."""
        info = self.sensors.get(sensor)
        if info is None:
            return f"sensor {sensor} (not defined)"
        text = str(info)
        if info.combined:
            base = [f"{self.sensors[s].kind} {self.sensors[s].watches}"
                    for s in self.sources(sensor)]
            if base:
                text += " (" + "; ".join(base) + ")"
        return text

    def describe_switch(self, switch: int) -> str:
        info = self.switches.get(switch)
        if info is None:
            return f"switch {switch} (not defined)"
        if info.kind == "SWITCH":
            return f"{info}"
        return f"switch {switch} = {self.expression(switch)}"

    # -- text --------------------------------------------------------------
    def control_text(self, control: int) -> str:
        """One control as lines: its target, initial state and switch stack, and
        under each switch the sensors it watches and what they measure."""
        info = self.controls[control]
        state = {True: "on at start", False: "off at start", None: "initial state not given"}
        head = f"control {info.id}: {info.target_text}, {state[info.initial]}"
        if info.nrep:
            head += (", cycle repeated forever" if info.nrep < 0
                     else f", cycle repeated {info.nrep} time(s)")
        lines = [head]
        if not info.switches:
            lines.append("  no switch")
        for position, switch in enumerate(info.switches, start=1):
            lines.append(f"  switch {position} of {len(info.switches)}: "
                         + self.describe_switch(switch))
            for basic in self.basic_switches(switch):
                if basic != switch:
                    lines.append(f"    {self.describe_switch(basic)}")
                for sensor in ([self.switches[basic].sensor]
                               if self.switches[basic].sensor is not None else []):
                    lines.append(f"      {self.describe_sensor(sensor)}")
        return "\n".join(lines)

    def text(self) -> str:
        """The whole network: every control, then the switches and sensors no
        control reaches."""
        blocks = [self.control_text(c) for c in sorted(self.controls)]
        reached_switches = {b for c in self.controls.values() for s in c.switches
                            for b in (s, *self._logic_below(s))}
        loose = [s for s in sorted(self.switches) if s not in reached_switches]
        if loose:
            blocks.append("switches no control uses:\n" + "\n".join(
                f"  {self.describe_switch(s)}" for s in loose))
        return "\n".join(blocks) if blocks else "no sensor control"

    def _logic_below(self, switch: int) -> set[int]:
        out: set[int] = set()
        stack = [switch]
        while stack:
            info = self.switches.get(stack.pop())
            if info is None or info.kind != "LOGIC":
                continue
            for term in info.terms:
                if abs(term) not in out:
                    out.add(abs(term))
                    stack.append(abs(term))
        return out

    __str__ = text


def _int(deck, value) -> int | None:
    resolved = deck.resolve(value)
    return resolved if isinstance(resolved, int) and not isinstance(resolved, bool) else None


def _text(value) -> str:
    return value.strip().upper() if isinstance(value, str) else ""


def _watches(kw, kind: str) -> str:
    v = kw.values
    if kind == "NODE":
        what = _text(v.get("ctype")) or "magnitude"
        node = f"node {v.get('node1')}" if not kw.is_set else f"node set {abs(v.get('node1') or 0)}"
        if v.get("node2"):
            node += f" relative to {'node set' if kw.is_set else 'node'} {v['node2']}"
        text = f"{what} of {node}"
        if v.get("vid"):
            text += f" along vector {v['vid']}"
        return text + (f", {_text(v.get('setopt'))} over the set" if _text(v.get("setopt")) else "")
    if kind == "ELEMENT":
        target = (f"{_text(v.get('etype'))} set {abs(v.get('elemid') or 0)}" if kw.is_set
                  else f"{_text(v.get('etype'))} element {v.get('elemid')}")
        text = f"{_text(v.get('ctype'))} {v.get('comp') or ''} of {target}".replace("  ", " ")
        return text + (f", {_text(v.get('setopt'))} over the set" if _text(v.get("setopt")) else "")
    if kind == "FORCE":
        return f"{_text(v.get('ftype'))} {v.get('typeid')} force {v.get('vid') or ''}".strip()
    if kind == "MISC":
        parts = [str(v[f"i{i}"]) for i in range(6) if v.get(f"i{i}") not in (None, "")]
        return f"{_text(v.get('mtype'))} {' '.join(parts)}".strip()
    return ""


def read_sensor_network(deck) -> SensorNetwork:
    """The sensors, switches and controls of ``deck`` as a :class:`SensorNetwork`.

    Ids written as ``&parameters`` are resolved; one that does not resolve is
    left out. A later definition of the same id replaces the earlier one (as
    LS-DYNA reads it) and the pair is listed in :attr:`SensorNetwork.duplicates`.
    """
    net = SensorNetwork()

    def put(table: dict, label: str, ident: int, info) -> None:
        if ident in table:
            net.duplicates.setdefault((label, ident), [table[ident].keyword]).append(info.keyword)
        table[ident] = info

    for kw in deck.keywords:
        if isinstance(kw, SensorControlKeyword):
            cid = _int(deck, kw.values.get("cntlid"))
            if cid is None:
                continue
            initstt = _text(kw.values.get("initstt"))
            is_eleset = _text(kw.values.get("type")) == "ELESET"
            estyp = _text(kw.values.get("estyp")) if is_eleset else None
            put(net.controls, "control", cid, ControlInfo(
                cid, kw, _text(kw.values.get("type")), _int(deck, kw.values.get("typeid")) or None,
                estyp or None, True if initstt == "ON" else False if initstt == "OFF" else None,
                _int(deck, kw.values.get("nrep")) or 0,
                tuple(s for i in range(1, 8)
                      if (s := _int(deck, kw.values.get(f"swit{i}"))))))
        elif isinstance(kw, SensorSwitchKeyword):
            sid = _int(deck, kw.values.get("switid"))
            if sid is not None:
                put(net.switches, "switch", sid, SwitchInfo(
                    sid, "SWITCH", kw, _int(deck, kw.values.get("sensid")),
                    _text(kw.values.get("logic")), deck.resolve(kw.values.get("value"))))
        elif isinstance(kw, SensorSwitchCalcLogicKeyword):
            sid = _int(deck, kw.values.get("switid"))
            if sid is not None:
                terms = tuple(t for t in (_int(deck, v) for v in kw.switches) if t)
                put(net.switches, "switch", sid, SwitchInfo(sid, "LOGIC", kw, terms=terms))
        elif isinstance(kw, tuple(_KINDS)):
            sid = _int(deck, kw.values.get("sensid"))
            if sid is None:
                continue
            kind = _KINDS[type(kw)]
            info = SensorInfo(sid, kind, kw, _watches(kw, kind))
            if isinstance(kw, SensorDefineCalcMathKeyword):
                info.calc = _text(kw.values.get("calc"))
                info.inputs = tuple(t for i in range(1, 7)
                                    if (t := _int(deck, kw.values.get(f"sens{i}"))))
            elif isinstance(kw, SensorDefineFunctionKeyword):
                info.function = _int(deck, kw.values.get("func"))
                info.inputs = tuple(i for i in (_int(deck, s) for s in kw.sensors) if i)
            elif isinstance(kw, SensorDefineElementKeyword | SensorDefineNodeKeyword):
                key = "elemid" if isinstance(kw, SensorDefineElementKeyword) else "node1"
                if kw.is_set and not _text(kw.values.get("setopt")):
                    member = _int(deck, kw.values.get(key))
                    if member:
                        what = (ids.NODE_SET if key == "node1" else ids._element_sensor_target(kw))
                        info.list_of = (what or "set", abs(member))
            put(net.sensors, "sensor", sid, info)
    return net


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SensorIssue:
    """One thing wrong with a sensor network, with where and why."""

    #: ``missing sensor``, ``missing switch``, ``missing control``, ``missing function``,
    #: ``cycle``, ``logic sign``, ``calc``, ``function count``, ``set mismatch``,
    #: ``setopt``, ``switch logic``, ``no switch``, ``duplicate id``, ``initial state``.
    kind: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


@dataclass
class SensorReport(CheckReport):
    """The result of :meth:`SensorCheck.run`."""

    issues: list[SensorIssue] = field(default_factory=list)
    network: SensorNetwork = field(default_factory=SensorNetwork)

    @property
    def ok(self) -> bool:
        """True when nothing is wrong with the sensor network."""
        return not self.issues

    def by_kind(self, kind: str) -> list[SensorIssue]:
        return [i for i in self.issues if i.kind == kind]

    def summary(self) -> str:
        n = self.network
        head = (f"sensors: {len(n.sensors)} sensor(s), {len(n.switches)} switch(es), "
                f"{len(n.controls)} control(s), {len(self.issues)} issue(s)")
        if not self.complete:
            head += f" ({self.coverage()})"
        if self.ok:
            return head + " -- OK"
        return "\n".join([head + ":", *(f"  [{i.kind}] {i}" for i in self.issues)])


class SensorCheck:
    """Checks on the sensor network of a deck.

    Finds: sensors, switches, controls and functions that are named and not
    defined; cycles among ``CALC-MATH`` / ``FUNCTION`` sensors and among
    ``CALC-LOGIC`` switches; ``SWIT1`` negative in a ``CALC-LOGIC``; a ``CALC``
    that is not in Table 42-2; a ``FUNCTION`` sensor whose number of sensors is
    not what ``SENS1`` says; set sensors (reporting one value per member) combined
    that do not use the same set; ``SETOPT`` with a negative ``ELEMID`` /
    ``NODE1``, or a ``SETOPT`` card missing where it is required; a switch whose
    ``LOGIC`` is not ``LT`` / ``GT``; a control with no switch or an initial
    state that is not ``ON`` / ``OFF``; an id defined twice.
    """

    def __init__(self, deck) -> None:
        self.deck = deck

    def run(self) -> SensorReport:
        net = read_sensor_network(self.deck)
        report = SensorReport(network=net)
        add = report.issues.append

        for (label, ident), kws in sorted(net.duplicates.items()):
            add(SensorIssue("duplicate id", f"{label} {ident}",
                            f"defined {len(kws)} times ({', '.join(k.name for k in kws)}); "
                            "the last one counts"))

        self._sensors(net, add)
        self._switches(net, add)
        self._controls(net, add)
        self._elements(net, add)
        self._references(net, add)
        return report

    # -- sensors --------------------------------------------------------------
    def _sensors(self, net: SensorNetwork, add) -> None:
        for sid, info in sorted(net.sensors.items()):
            where = f"sensor {sid}"
            kw = info.keyword
            for source in info.inputs:
                if abs(source) not in net.sensors:
                    add(SensorIssue("missing sensor", where,
                                    f"{info.kind} uses sensor {abs(source)}, which is not defined"))
            if info.kind == "CALC-MATH" and info.calc not in CALC_FUNCTIONS:
                add(SensorIssue("calc", where,
                                f"CALC {info.calc or '(blank)'!r} is not a function of Table 42-2 "
                                f"({', '.join(CALC_FUNCTIONS)})"))
            if info.kind == "FUNCTION":
                if info.function is None or self.deck.definition(ids.CURVE, info.function) is None:
                    add(SensorIssue("missing function", where,
                                    f"FUNC {info.function} is not defined (*DEFINE_FUNCTION)"))
                count = SensorDefineFunctionKeyword.declared_count(kw.values)
                if count is not None:
                    found = len(kw.listed)
                    if count > SensorDefineFunctionKeyword.MAX_SENSORS:
                        add(SensorIssue("function count", where,
                                        f"SENS1 = {-count} asks for {count} sensors, the limit is "
                                        f"{SensorDefineFunctionKeyword.MAX_SENSORS}"))
                    elif found != count:
                        add(SensorIssue("function count", where,
                                        f"SENS1 = {-count} says {count} sensor(s), the cards hold "
                                        f"{found}"))
            if info.combined:
                sets = {net.sensors[s].list_of for s in map(abs, info.inputs)
                        if s in net.sensors and net.sensors[s].list_of}
                if len(sets) > 1:
                    names = ", ".join(f"{k} {i}" for k, i in sorted(sets))
                    add(SensorIssue("set mismatch", where,
                                    f"combines set sensors of different sets ({names}); "
                                    "they must all use the same set"))
        for cycle in _cycles({sid: [abs(i) for i in info.inputs if abs(i) in net.sensors]
                              for sid, info in net.sensors.items()}):
            add(SensorIssue("cycle", f"sensor {cycle[0]}",
                            "sensors combine each other in a cycle: "
                            + " -> ".join(map(str, cycle))))

    # -- switches -----------------------------------------------------------
    def _switches(self, net: SensorNetwork, add) -> None:
        for sid, info in sorted(net.switches.items()):
            where = f"switch {sid}"
            if info.kind == "SWITCH":
                if info.sensor not in net.sensors:
                    add(SensorIssue("missing sensor", where,
                                    f"watches sensor {info.sensor}, which is not defined"))
                if info.logic not in SWITCH_LOGICS:
                    add(SensorIssue("switch logic", where,
                                    f"LOGIC {info.logic or '(blank)'!r} must be LT or GT"))
                continue
            if info.terms and info.terms[0] < 0:
                add(SensorIssue("logic sign", where,
                                f"SWIT1 = {info.terms[0]} is negative; it must be positive"))
            for term in info.terms:
                if abs(term) not in net.switches:
                    add(SensorIssue("missing switch", where,
                                    f"uses switch {abs(term)}, which is not defined"))
        for cycle in _cycles({sid: [abs(t) for t in info.terms if abs(t) in net.switches]
                              for sid, info in net.switches.items() if info.kind == "LOGIC"}):
            add(SensorIssue("cycle", f"switch {cycle[0]}",
                            "switches combine each other in a cycle: "
                            + " -> ".join(map(str, cycle))))

    # -- controls -----------------------------------------------------------
    def _controls(self, net: SensorNetwork, add) -> None:
        for cid, info in sorted(net.controls.items()):
            where = f"control {cid}"
            if not info.switches:
                add(SensorIssue("no switch", where, f"{info.target_text} has no switch"))
            for switch in info.switches:
                if switch not in net.switches:
                    add(SensorIssue("missing switch", where,
                                    f"uses switch {switch}, which is not defined"))
            if info.initial is None:
                state = info.keyword.values.get("initstt")
                add(SensorIssue("initial state", where,
                                f"INITSTT {state or '(blank)'!r} is neither ON nor OFF"))

    # -- element and node sensors ----------------------------------------------
    def _elements(self, net: SensorNetwork, add) -> None:
        for info in net.sensors.values():
            kw = info.keyword
            where = f"sensor {info.id}"
            if isinstance(kw, SensorDefineElementKeyword | SensorDefineNodeKeyword) and kw.is_set:
                key = "elemid" if isinstance(kw, SensorDefineElementKeyword) else "node1"
                member = _int(self.deck, kw.values.get(key))
                if _text(kw.values.get("setopt")) and member is not None and member < 0:
                    add(SensorIssue("setopt", where,
                                    f"SETOPT {_text(kw.values.get('setopt'))} is given and "
                                    f"{key.upper()} = {member} is negative; it must be positive"))

    # -- what names a switch or a control from elsewhere ----------------------------
    def _references(self, net: SensorNetwork, add) -> None:
        for kw in self.deck.keywords:
            if isinstance(kw, DefineCurveFunctionKeyword):
                for ref in kw.control_refs:
                    cid = _int(self.deck, ref)
                    if cid is not None and cid not in net.controls:
                        where = f"curve function {kw.header.get('lcid')}"
                        add(SensorIssue("missing control", where,
                                        f"SENSOR({cid}) names a control that is not defined"))
            elif kw.name.upper().startswith("*TERMINATION_SENSOR"):
                switch = _int(self.deck, kw.values.get("switid"))
                if switch and switch not in net.switches:
                    add(SensorIssue("missing switch", "*TERMINATION_SENSOR",
                                    f"uses switch {switch}, which is not defined"))


def _cycles(graph: dict[int, list[int]]) -> list[list[int]]:
    """One representative cycle (as ``a -> b -> ... -> a``) per strongly cyclic node set."""
    found: list[list[int]] = []
    done: set[int] = set()
    reported: set[frozenset] = set()
    for start in sorted(graph):
        if start in done:
            continue
        path: list[int] = []
        on_path: dict[int, int] = {}
        stack = [(start, iter(graph[start]))]
        path.append(start)
        on_path[start] = 0
        while stack:
            node, children = stack[-1]
            for child in children:
                if child in on_path:
                    cycle = path[on_path[child]:]
                    key = frozenset(cycle)
                    if key not in reported:
                        reported.add(key)
                        found.append([*cycle, child])
                elif child not in done and child in graph:
                    on_path[child] = len(path)
                    path.append(child)
                    stack.append((child, iter(graph[child])))
                    break
            else:
                stack.pop()
                path.pop()
                del on_path[node]
                done.add(node)
    return found
