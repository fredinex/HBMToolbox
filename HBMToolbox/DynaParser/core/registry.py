"""Keyword registry and canonical export ordering.

Two responsibilities:

* map a raw ``*NAME[_OPTION]`` line to the keyword class that handles it
  (falling back to :class:`~HBMToolbox.DynaParser.core.generic.GenericKeyword`), and
* rank a keyword name for the canonical export order (planning.txt section 6),
  so the writer can sort keywords regardless of their order on input.
"""

from __future__ import annotations

from functools import cache

from .keyword import Keyword

#: Canonical keyword export order -- the SINGLE SOURCE OF TRUTH the writer uses
#: to sort keywords on output (planning.txt section 6 documents the rationale).
#: To MANUALLY ADAPT THE OUTPUT ORDER, reorder the lines below: the writer emits
#: keywords in this order (top first, bottom last), regardless of input order.
#: ``*KEYWORD`` must stay first and ``*END`` last; a name not listed ranks just
#: before ``*END``. Entries ending in ``*`` are family prefixes; the rest match a
#: keyword and its option suffixes (numeric aliases like ``*MAT_006`` sit next to
#: their canonical name and share its slot).
EXPORT_ORDER: list[str] = [
    "*KEYWORD",
    "*TITLE",
    "*PARAMETER",
    "*PARAMETER_EXPRESSION",
    # A *HASH block is written as one piece -- its members are relocated inside
    # it -- so this rank places the whole block, contents and all. High, because
    # what a block holds is arbitrary: above the includes it may declare a search
    # path for, above the parameters' users, and out of the way of everything
    # whose own slot it would otherwise have to sit in the middle of.
    "*HASH",
    # A *VENDOR_BEGIN block likewise: its members are written inside it, and the
    # license its card names holds only there.
    "*VENDOR_BEGIN",
    "*DEFINE_TRANSFORMATION",
    # *INCLUDE_PATH before *INCLUDE: the search path has to be declared above the
    # includes that need it, in the solver and in this reader alike (both resolve
    # an include as they reach it), so writing it below them writes a deck whose
    # includes no longer resolve.
    "*INCLUDE_PATH",
    "*INCLUDE",
    "*INCLUDE_TRANSFORM",
    "*CONTROL_ACCURACY",
    "*CONTROL_BULK_VISCOSITY",
    "*CONTROL_CONTACT",
    "*CONTROL_DYNAMIC_RELAXATION",
    "*CONTROL_ENERGY",
    "*CONTROL_HOURGLASS",
    "*CONTROL_MAT",
    "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION",
    "*CONTROL_MPP_IO_LSTC_REDUCE",
    "*CONTROL_MPP_IO_NOBEAMOUT",
    "*CONTROL_MPP_IO_NODUMP",
    "*CONTROL_MPP_IO_NOFULL",
    "*CONTROL_COUPLING",
    "*CONTROL_OUTPUT",
    "*CONTROL_PARALLEL",
    "*CONTROL_REQUIRE_REVISION",
    "*CONTROL_RIGID",
    "*CONTROL_SHELL",
    "*CONTROL_SOLID",
    "*CONTROL_SOLUTION",
    "*CONTROL_TERMINATION",
    "*CONTROL_TIMESTEP",
    # every other *CONTROL_ keyword, after the ones named above
    "*CONTROL_*",
    "*DATABASE_ABSTAT",
    "*DATABASE_BNDOUT",
    "*DATABASE_CURVOUT",
    "*DATABASE_DEFORC",
    "*DATABASE_ELOUT",
    "*DATABASE_GLSTAT",
    "*DATABASE_JNTFORC",
    "*DATABASE_MATSUM",
    "*DATABASE_NCFORC",
    "*DATABASE_NODFOR",
    "*DATABASE_NODOUT",
    "*DATABASE_RBDOUT",
    "*DATABASE_RCFORC",
    "*DATABASE_RWFORC",
    "*DATABASE_SBTOUT",
    "*DATABASE_SECFORC",
    "*DATABASE_SLEOUT",
    "*DATABASE_SPCFORC",
    "*DATABASE_SWFORC",
    "*DATABASE_FORMAT",
    "*DATABASE_BINARY_D3PLOT",
    "*DATABASE_BINARY_INTFOR",
    "*DATABASE_EXTENT_BINARY",
    "*DATABASE_EXTENT_D3PART",
    "*DATABASE_HISTORY_NODE",
    "*DATABASE_HISTORY_NODE_ID",
    "*DATABASE_HISTORY_NODE_LOCAL",
    "*DATABASE_HISTORY_NODE_LOCAL_ID",
    "*DATABASE_HISTORY_NODE_SET",
    "*DATABASE_HISTORY_NODE_SET_LOCAL",
    "*DATABASE_HISTORY_SHELL",
    "*DATABASE_HISTORY_SHELL_ID",
    "*DATABASE_HISTORY_SHELL_SET",
    "*DATABASE_HISTORY_SOLID",
    "*DATABASE_HISTORY_SOLID_ID",
    "*DATABASE_HISTORY_SOLID_SET",
    "*DATABASE_HISTORY_BEAM",
    "*DATABASE_HISTORY_BEAM_ID",
    "*DATABASE_HISTORY_BEAM_SET",
    "*DATABASE_HISTORY_DISCRETE",
    "*DATABASE_HISTORY_DISCRETE_ID",
    "*DATABASE_HISTORY_DISCRETE_SET",
    "*DATABASE_CROSS_SECTION_PLANE",
    "*DATABASE_CROSS_SECTION_PLANE_ID",
    "*DATABASE_CROSS_SECTION_SET",
    "*DATABASE_CROSS_SECTION_SET_ID",
    "*MAT_ADD_EROSION",
    "*MAT_ADD_DAMAGE_GISSMO",
    "*MAT_ELASTIC",
    "*MAT_001",
    "*MAT_VISCOELASTIC",
    "*MAT_006",
    "*MAT_PIECEWISE_LINEAR_PLASTICITY",
    "*MAT_024",
    "*MAT_DAMAGE_2",
    "*MAT_105",
    "*MAT_ISOTROPIC_ELASTIC_PLASTIC",
    "*MAT_012",
    "*MAT_MUSCLE",
    "*MAT_156",
    "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY",
    "*MAT_123",
    "*MAT_SIMPLIFIED_RUBBER",
    "*MAT_181",
    "*MAT_FABRIC",
    "*MAT_034",
    "*MAT_RIGID",
    "*MAT_020",
    "*MAT_NULL",
    "*MAT_009",
    "*MAT_PLASTIC_KINEMATIC",
    "*MAT_003",
    "*MAT_KELVIN-MAXWELL_VISCOELASTIC",
    "*MAT_061",
    "*MAT_VISCOUS_FOAM",
    "*MAT_062",
    "*MAT_CRUSHABLE_FOAM",
    "*MAT_063",
    "*MAT_CABLE_DISCRETE_BEAM",
    "*MAT_071",
    "*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM",
    "*MAT_068",
    "*MAT_LOW_DENSITY_FOAM",
    "*MAT_057",
    "*MAT_DAMPER_VISCOUS",
    "*MAT_S02",
    "*MAT_GENERAL_VISCOELASTIC",
    "*MAT_076",
    "*MAT_OGDEN_RUBBER",
    "*MAT_077_O",
    "*MAT_PLASTICITY_WITH_DAMAGE",
    "*MAT_081",
    "*MAT_082",
    "*MAT_FU_CHANG_FOAM",
    "*MAT_083",
    "*MAT_PLASTICITY_COMPRESSION_TENSION",
    "*MAT_124",
    "*MAT_SPRING_MUSCLE",
    "*MAT_S15",
    "*MAT_SPRING_ELASTIC",
    "*MAT_S01",
    "*MAT_SPRING_GENERAL_NONLINEAR",
    "*MAT_S06",
    "*MAT_SPRING_NONLINEAR_ELASTIC",
    "*MAT_S04",
    "*MAT_SEATBELT",
    "*MAT_B01",
    "*MAT_SPOTWELD",
    "*MAT_100",
    "*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM",
    "*MAT_067",
    "*EOS_GRUNEISEN",
    # A user integration rule above the sections that name it (by a negative
    # QR), the way *INCLUDE_PATH sits above the includes that need it -- though
    # here it is for the reader's sake rather than the solver's.
    "*INTEGRATION_BEAM",
    "*INTEGRATION_SHELL",
    "*SECTION_DISCRETE",
    "*SECTION_SHELL",
    "*SECTION_TSHELL",
    "*SECTION_SOLID",
    "*SECTION_BEAM",
    "*SECTION_SEATBELT",
    "*HOURGLASS",
    "*PART",
    "*NODE",
    "*NODE_THICKNESS",
    "*NODE_TRANSFORM",
    "*ELEMENT_SHELL",
    "*ELEMENT_SOLID",
    "*ELEMENT_TSHELL",
    # ... with its option cards, and *ELEMENT_BEAM_PULLEY, by prefix.
    "*ELEMENT_BEAM",
    "*ELEMENT_INERTIA",
    "*ELEMENT_DISCRETE",
    "*ELEMENT_MASS",
    "*ELEMENT_MASS_NODE_SET",
    "*ELEMENT_MASS_PART",
    "*ELEMENT_PLOTEL",
    "*ELEMENT_SEATBELT",
    "*ELEMENT_SEATBELT_ACCELEROMETER",
    "*ELEMENT_SEATBELT_SENSOR",
    "*ELEMENT_SEATBELT_SLIPRING",
    "*ELEMENT_SEATBELT_RETRACTOR",
    "*ELEMENT_SEATBELT_PRETENSIONER",
    "*DEFINE_COORDINATE",
    # ... and *DEFINE_VECTOR_NODES, which shares this slot by prefix.
    "*DEFINE_VECTOR",
    # The whole *DEFINE_TABLE family shares this one slot (_2D, _3D, _{X}D,
    # _COMPACT, _MATRIX all match by prefix), and their order among themselves is
    # free: only the plain *DEFINE_TABLE has a positional requirement, and it
    # writes its own curves inside its block rather than relying on the order
    # here. It sits above *DEFINE_CURVE so a table's curves read below it.
    "*DEFINE_TABLE",
    "*DEFINE_CURVE",
    "*DEFINE_CURVE_FUNCTION",
    "*DEFINE_CURVE_SMOOTH",
    "*DEFINE_FUNCTION",
    "*DAMPING_GLOBAL",
    "*DAMPING_PART_STIFFNESS",
    "*DAMPING_PART_STIFFNESS_SET",
    # ... and its _ORIENTATION / _SCALING relatives, by prefix.
    "*DEFINE_FRICTION",
    "*DEFINE_STAGED_CONSTRUCTION_PART",
    "*CONSTRAINED_EXTRA_NODES",
    "*CONSTRAINED_NODAL_RIGID_BODY",
    "*CONSTRAINED_RIGID_BODIES",
    "*CONSTRAINED_INTERPOLATION",
    "*CONSTRAINED_JOINT",
    "*CONSTRAINED_SPOTWELD",
    # ... and the _AUTOMATIC / _INERTIA forms, which share this slot by prefix.
    "*DEFORMABLE_TO_RIGID",
    "*BOUNDARY_SPC",
    "*BOUNDARY_PRESCRIBED_MOTION",
    "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY",
    "*INITIAL_VELOCITY",
    "*INITIAL_VELOCITY_NODE",
    "*INITIAL_VELOCITY_RIGID_BODY",
    "*INITIAL_VELOCITY_GENERATION",
    # The state a dynain carries. One entry each, their _SET / _RAMP options
    # following by prefix; the foam reference geometry goes above the strains
    # and stresses because a material that has one ignores them.
    "*INITIAL_FOAM_REFERENCE_GEOMETRY",
    "*INITIAL_STRAIN",
    "*INITIAL_STRESS",
    # ... and the perturbation of a model that is otherwise too perfect to buckle.
    "*PERTURBATION",
    "*LOAD_BODY",
    "*LOAD_NODE",
    "*LOAD_RIGID_BODY",
    "*LOAD_SHELL",
    "*SET_NODE",
    "*SET_PART",
    "*SET_SHELL",
    "*SET_SOLID",
    "*SET_SEGMENT",
    "*CONTACT",
    "*RIGIDWALL_PLANAR",
    "*RIGIDWALL_PLANAR_ID",
    "*AIRBAG_SIMPLE_AIRBAG_MODEL",
    "*AIRBAG_REFERENCE_GEOMETRY",
    "*AIRBAG_SHELL_REFERENCE_GEOMETRY",
    # The sensor network: what is measured, combined, switched, controlled.
    "*SENSOR_DEFINE_NODE",
    "*SENSOR_DEFINE_ELEMENT",
    "*SENSOR_DEFINE_FORCE",
    "*SENSOR_DEFINE_MISC",
    "*SENSOR_DEFINE_CALC-MATH",
    "*SENSOR_DEFINE_FUNCTION",
    "*SENSOR_SWITCH",
    "*SENSOR_SWITCH_CALC-LOGIC",
    "*SENSOR_SWITCH_SHELL_TO_VENT",
    "*SENSOR_CONTROL",
    # commented-out keyword blocks are grouped just before the terminator
    "*COMMENT",
    "*END",
    # LS-PrePost *GROUP blocks are written after the *END terminator.
    "*GROUP",
]

_END_RANK = EXPORT_ORDER.index("*END")

#: PRIMER "tree file" keywords are emitted after *END (even after *GROUP), and
#: share a single rank so the writer's stable sort keeps them in their original
#: order -- preserving the *DUMMY_START ... *DUMMY_END framing across dummies.
_PRIMER_KEYWORDS = frozenset({
    "*DUMMY_START", "*DUMMY_END", "*H_POINT", "*UNITS", "*AXES",
    "*DYNA_POSITION", "*ASSEMBLY", "*POINT_LOCATION", "*POINT_NODE", "*POSITION",
})
_PRIMER_RANK = float(len(EXPORT_ORDER))


def is_post_end(name: str) -> bool:
    """Whether a keyword is one the writer puts after ``*END`` (``*GROUP``, the
    PRIMER tree keywords) -- the only ones read as model content past the
    terminator, because their files carry them there.

    >>> is_post_end("*GROUP"), is_post_end("*DUMMY_START"), is_post_end("*PART")
    (True, True, False)
    """
    return export_rank(name) > _END_RANK


#: name -> keyword class. Populated by ``register`` as real classes are added.
_REGISTRY: dict[str, type[Keyword]] = {}

#: (prefix, class) families matched by prefix, e.g. ("*CONTACT_", ContactKeyword).
_FAMILIES: list[tuple[str, type[Keyword]]] = []


def register_family(prefix: str):
    """Decorator: register a class to handle every keyword starting with ``prefix``.

    Used for large families with one shared card layout (e.g. ``*CONTACT_``).
    Exact and ``_TITLE`` lookups take precedence over family matches, and among
    families the longest matching prefix wins -- so a narrower family carves
    itself out of a wider one (``*CONTACT_2D_`` out of ``*CONTACT_``) without
    the declarations having to be in any particular order.
    """

    def decorate(cls: type[Keyword]) -> type[Keyword]:
        _FAMILIES.append((prefix.upper(), cls))
        return cls

    return decorate


def register(cls: type[Keyword]) -> type[Keyword]:
    """Register a keyword class under its ``keyword`` name (and any ``aliases``).

    Intended as a decorator on concrete keyword classes. A class may set an
    ``aliases`` list to register additional names handled by the same class
    (e.g. ``*SET_NODE`` and ``*SET_NODE_LIST``).
    """
    if not cls.keyword:
        raise ValueError(f"{cls.__name__} has no 'keyword' name set")
    for name in [cls.keyword, *getattr(cls, "aliases", [])]:
        _REGISTRY[name.upper()] = cls
    return cls


def registered_classes() -> dict[str, type[Keyword]]:
    """Return ``{class_name: class}`` for every registered keyword class.

    Covers both exact/aliased registrations and prefix families, de-duplicated by
    class. Used to re-export the concrete keyword classes from the package's top
    level so decks can be built without importing from ``...keywords.*``.
    """
    classes = (*_REGISTRY.values(), *(cls for _, cls in _FAMILIES))
    return {cls.__name__: cls for cls in classes}


def keyword_name(keyword_line: str) -> str:
    """Extract the keyword name (first whitespace-delimited token), uppercased.

    Examples
    --------
    >>> keyword_name("*KEYWORD LONG=Y")
    '*KEYWORD'
    >>> keyword_name("*ELEMENT_SHELL_THICKNESS")
    '*ELEMENT_SHELL_THICKNESS'
    >>> keyword_name("*NODE%"), keyword_name("*NODE +")
    ('*NODE', '*NODE')

    A format suffix (``+``, ``-``, ``%``; see
    :func:`~HBMToolbox.DynaParser.io.formats.suffix_mode`) is not part of the
    name, whether or not a space separates it.
    """
    name = keyword_line.split()[0].upper()
    if len(name) > 1 and name[-1] in "+-%":
        name = name[:-1]
    return name


def _runs_of_options(rest: str, options: tuple[str, ...]) -> bool:
    """Whether ``rest`` (e.g. ``"_MIDFAIL_2D"``) is a run of declared options.

    Matched longest-first so a longer option is never mistaken for a shorter
    one that prefixes it (``_RCDC1980`` for ``_RCDC``), and each match has to
    end on an underscore boundary so ``_RCDC`` cannot eat into ``_RCDC1980``.
    """
    for option in sorted(options, key=len, reverse=True):
        if rest == option:
            return True
        if rest.startswith(option + "_") and _runs_of_options(rest[len(option):], options):
            return True
    return False


def _resolve_options(name: str) -> type[Keyword] | None:
    """The class for ``*BASE_OPT1_OPT2...``, each ``OPT`` one the class declares.

    LS-DYNA lets a keyword carry several options at once, in any order
    (``*MAT_024_MIDFAIL_2D`` and ``*MAT_024_2D_MIDFAIL`` are the same
    material), so the combinations are matched rather than registered: the
    longest registered prefix whose declared ``OPTIONS`` account for the whole
    remainder wins. A class that declares no options never matches here, so an
    unmodelled relative of a supported keyword (``*MAT_ELASTIC_PLASTIC_THERMAL``
    against ``*MAT_ELASTIC``) stays unsupported. Nor does a combination the
    class's ``options_supported(name)`` turns down -- options that exclude each
    other, or whose cards' relative order the manual leaves open.
    """
    tokens = name.split("_")
    for cut in range(len(tokens) - 1, 0, -1):
        base = "_".join(tokens[:cut])
        cls = _REGISTRY.get(base)
        options = getattr(cls, "OPTIONS", ())
        if options and _runs_of_options(name[len(base):], tuple(options)):
            supported = getattr(cls, "options_supported", None)
            return cls if supported is None or supported(name) else None
    return None


def resolve(keyword_line: str) -> tuple[type[Keyword] | None, str]:
    """Resolve a keyword line to ``(class, normalised_name)``.

    Unregistered (unsupported) keywords resolve to ``(None, name)``; the reader
    collects those separately rather than exporting them. Option suffixes are
    resolved against the class's declared ``OPTIONS`` (see
    :func:`_resolve_options`), with ``_TITLE`` allowed last as always.
    """
    name = keyword_name(keyword_line)
    cls = _REGISTRY.get(name)
    if cls is not None:
        return cls, name
    # *NAME[_OPTION...][_TITLE]: strip the title option, then match the rest.
    titled = name.endswith("_TITLE")
    stem = name[: -len("_TITLE")] if titled else name
    cls = _REGISTRY.get(stem) if titled else None
    if cls is None:
        cls = _resolve_options(stem)
    if cls is not None and (not titled or getattr(cls, "HAS_TITLE_OPTION", False)):
        return cls, name
    # Family resolution: e.g. any *CONTACT_* -> ContactKeyword. The *longest*
    # matching prefix wins, so a family may be carved out of a wider one
    # (*CONTACT_2D_ out of *CONTACT_) without the two having to be declared in
    # any particular order -- most specific wins, as everywhere else here.
    best: tuple[str, type[Keyword]] | None = None
    for prefix, family_cls in _FAMILIES:
        if name.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, family_cls)
    if best is not None:
        return best[1], name
    return None, name


@cache
def export_rank(name: str) -> float:
    """Return the canonical export-order rank of a keyword name.

    Lower sorts first. Unknown keywords rank just before ``*END`` so they are
    emitted last but never after the terminator.

    Pure in ``name`` (``EXPORT_ORDER`` is a module constant), so the result is
    memoized: the writer sorts every keyword by this rank, and a deck has only a
    few dozen distinct keyword names, turning a per-keyword linear scan of
    ``EXPORT_ORDER`` into a dict lookup.

    Examples
    --------
    >>> export_rank("*KEYWORD")
    0.0
    >>> export_rank("*CONTROL_TERMINATION") == EXPORT_ORDER.index("*CONTROL_TERMINATION")
    True
    >>> export_rank("*DEFINE_CURVE_FUNCTION") > export_rank("*DEFINE_CURVE")
    True
    >>> export_rank("*FOO_UNKNOWN") < export_rank("*END")
    True
    """
    name = name.strip().upper()
    if name in _PRIMER_KEYWORDS:
        return _PRIMER_RANK
    best_idx: int | None = None
    best_len = -1
    for idx, entry in enumerate(EXPORT_ORDER):
        if entry.endswith("*"):
            prefix = entry[:-1]
            matches, length = name.startswith(prefix), len(prefix)
        else:
            matches = name == entry or name.startswith(entry + "_") or name.startswith(entry)
            length = len(entry)
        if matches and length > best_len:
            best_idx, best_len = idx, length
    if best_idx is not None:
        return float(best_idx)
    return _END_RANK - 0.5
