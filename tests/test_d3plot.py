"""Tests for the d3plot / d3part reader.

There is no binary fixture in the repo, so these tests *synthesise* a minimal but
structurally valid single-precision d3plot in memory (header + geometry +
user-id numbering + two states) and check the reader recovers every array. This
doubles as an executable spec of the word layout the reader assumes.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools import D3plot, D3plotError

# --- synthetic geometry ------------------------------------------------------

N_NODES = 5
N_SOLIDS = 1
N_BEAMS = 1
N_SHELLS = 2
N_PARTS = 3
NGLBV = 6
N_STATES = 2

# result-block layout exercised by the tests:
#   shells: 3 layers x (6 stress + 1 pstrain) + 8 forces + 4 extra + 12 strain = 45
#   solids: 6 stress + 1 pstrain + 6 history(=strain) = 13
N_SHELL_LAYERS = 3
NEIPH = 6            # solid history vars (the last 6 = strain tensor here)
NV2D = N_SHELL_LAYERS * (6 + 1) + 8 + 4 + 12
NV3D = 6 + 1 + NEIPH
NV1D = 6
IDTDT_STRAIN = 10000    # 5th digit set -> element strain present

NODE_IDS = [11, 22, 33, 44, 55]
PART_IDS = [100, 200, 300]
SOLID_IDS = [1001]
BEAM_IDS = [2001]
SHELL_IDS = [3001, 3002]

# 1-based internal connectivity (position in the node array, not the user id)
SOLID_CONN = [1, 2, 3, 4, 5, 1, 2, 3]
BEAM_CONN = [1, 2, 0, 0, 0]
SHELL_CONN = [[1, 2, 3, 4], [2, 3, 4, 5]]


def _header(maxint: int) -> np.ndarray:
    h = np.zeros(64, dtype="<i4")
    h[11] = 1            # filetype d3plot
    h[15] = 4            # ndim (4 -> unpacked, reduces to 3, no material section)
    h[16] = N_NODES
    h[17] = 6            # icode
    h[18] = NGLBV
    h[20] = 1            # iu (displacement)
    h[21] = 1            # iv (velocity)
    h[23] = N_SOLIDS     # nel8
    h[24] = 1            # nummat8
    h[27] = NV3D
    h[28] = N_BEAMS      # nel2
    h[29] = 1
    h[30] = NV1D
    h[31] = N_SHELLS     # nel4
    h[32] = 1
    h[33] = NV2D
    h[34] = NEIPH        # neiph (solid history vars)
    h[36] = maxint       # maxint (layers; <=-10000 -> element deletion)
    narbs = 10 + N_NODES + N_SOLIDS + N_BEAMS + N_SHELLS + 3 * N_PARTS
    h[39] = narbs
    h[43] = 1000         # ioshl1 -> shell + solid stress
    h[44] = 1000         # ioshl2 -> shell + solid effective plastic strain
    h[45] = 1000         # ioshl3 -> shell force resultants
    h[46] = 1000         # ioshl4 -> shell thickness / internal energy
    h[51] = N_PARTS      # nmmat
    h[56] = IDTDT_STRAIN
    return h


def _geometry() -> bytes:
    coords = np.array([[i, i + 0.5, i + 0.25] for i in range(N_NODES)], dtype="<f4")
    solids = np.array(SOLID_CONN + [1], dtype="<i4")                       # + part
    beams = np.array(BEAM_CONN + [2], dtype="<i4")
    shells = np.array([conn + [3] for conn in SHELL_CONN], dtype="<i4").ravel()
    return coords.tobytes() + solids.tobytes() + beams.tobytes() + shells.tobytes()


def _numbering() -> bytes:
    head = np.array([1, 0, 0, 0, 0, N_NODES, N_SOLIDS, N_BEAMS, N_SHELLS, 0], dtype="<i4")
    ids = np.array(NODE_IDS + SOLID_IDS + BEAM_IDS + SHELL_IDS
                   + PART_IDS * 3, dtype="<i4")
    return head.tobytes() + ids.tobytes()


def _words_per_state(deletion: bool) -> int:
    wps = 1 + NGLBV + (3 + 3) * N_NODES + NV3D * N_SOLIDS + NV1D * N_BEAMS + NV2D * N_SHELLS
    if deletion:
        wps += N_SOLIDS + N_BEAMS + N_SHELLS
    return wps


def _states(deletion: bool) -> tuple[bytes, np.ndarray]:
    """Build the state block and return (bytes, per-state displacement array)."""
    wps = _words_per_state(deletion)
    block = np.zeros((N_STATES, wps), dtype="<f4")
    disp = np.zeros((N_STATES, N_NODES, 3), dtype="<f4")
    for s in range(N_STATES):
        col = 0
        block[s, col] = 0.1 * s                     # time
        col += 1
        block[s, col:col + NGLBV] = np.arange(NGLBV) + 100 * s
        col += NGLBV
        for n in range(N_NODES):
            for d in range(3):
                disp[s, n, d] = 1000 * s + 10 * n + d
        block[s, col:col + 3 * N_NODES] = disp[s].ravel()
        col += 3 * N_NODES
        block[s, col:col + 3 * N_NODES] = -disp[s].ravel()   # velocity = -disp
        col += 3 * N_NODES
        # element result blocks: each element's var vector is 0, 1, 2, ... so a
        # decoded field's value equals its column index in the raw block.
        for n_elem, n_vars in ((N_SOLIDS, NV3D), (N_BEAMS, NV1D), (N_SHELLS, NV2D)):
            ramp = np.tile(np.arange(n_vars, dtype="<f4"), n_elem)
            block[s, col:col + n_elem * n_vars] = ramp
            col += n_elem * n_vars
        if deletion:
            block[s, col:col + N_SOLIDS + N_BEAMS + N_SHELLS] = 1.0
    return block.tobytes(), disp


def _write_d3plot(path, *, maxint: int = 3, deletion: bool = False) -> np.ndarray:
    state_bytes, disp = _states(deletion)
    buf = _header(maxint).tobytes() + _geometry() + _numbering() + state_bytes
    path.write_bytes(buf)
    return disp


def _write_split_d3plot(path, *, maxint: int = 3, deletion: bool = False):
    """The same database as :func:`_write_d3plot`, split over two members.

    One state in ``d3plot`` and one in ``d3plot01``, each padded out to a
    512-word block the way LS-DYNA writes them -- so the reader has to find each
    member's real end and stitch two runs into one state axis.
    """
    state_bytes, disp = _states(deletion)
    wps_bytes = _words_per_state(deletion) * 4
    pad = b"\x00" * (512 * 4)
    path.write_bytes(_header(maxint).tobytes() + _geometry() + _numbering()
                     + state_bytes[:wps_bytes] + pad)
    path.with_name(path.name + "01").write_bytes(state_bytes[wps_bytes:] + pad)
    return disp


# --- tests -------------------------------------------------------------------

def test_nodal_max_principal_strain(tmp_path):
    # end-to-end: map a display surface's faces to the d3plot's element strain,
    # average the tensor onto the nodes and take the first principal value.
    from HBMToolbox.Tools import SurfaceMesh, nodal_max_principal_strain

    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))

    # two triangles standing in for the two shell elements 3001 / 3002
    mesh = SurfaceMesh(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
        node_ids=np.array([11, 22, 33, 44]),
        faces=[(0, 1, 2), (1, 2, 3)],
        face_pid=np.array([300, 300]),
        face_eid=np.array(SHELL_IDS),
        face_kind=np.array([SurfaceMesh.SHELL, SurfaceMesh.SHELL], dtype=np.int8))

    vals = nodal_max_principal_strain(mesh, d3)
    assert len(vals) == d3.n_states
    # shell strain is columns 32..43 (inner/outer x 6); the field is the mean of
    # the two surfaces, then its max principal -- identical at every node here.
    surface_mean = np.arange(32, 44, dtype=float).reshape(2, 6).mean(axis=0)
    expected = D3plot.max_principal_strain(surface_mean)
    for frame in vals:
        assert frame.shape == (mesh.n_vertices,)
        np.testing.assert_allclose(frame, expected)

    # a solid free face resolves to the solid strain (trailing 6 history vars)
    solid_mesh = SurfaceMesh(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        node_ids=np.array([11, 22, 33]),
        faces=[(0, 1, 2)],
        face_pid=np.array([100]),
        face_eid=np.array(SOLID_IDS),
        face_kind=np.array([SurfaceMesh.SOLID], dtype=np.int8))
    solid_expected = D3plot.max_principal_strain(np.arange(7, 13, dtype=float))
    np.testing.assert_allclose(nodal_max_principal_strain(solid_mesh, d3)[0],
                               solid_expected)


def test_header_and_geometry(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))

    assert d3.header.filetype == "d3plot"
    assert d3.header.wordsize == 4
    assert d3.header.n_nodes == N_NODES
    assert d3.n_states == N_STATES

    assert d3.node_ids.tolist() == NODE_IDS
    assert d3.part_ids.tolist() == PART_IDS
    assert d3.element_shell_ids.tolist() == SHELL_IDS
    # connectivity is 0-based into node_coordinates
    np.testing.assert_array_equal(
        d3.element_shell_node_indexes, np.array(SHELL_CONN) - 1)
    np.testing.assert_array_equal(d3.element_solid_node_indexes[0], np.array(SOLID_CONN) - 1)
    # shells belong to the third part (index 2 -> id 300)
    assert d3.part_id_of_state_index("shell").tolist() == [300, 300]

    coords = d3.node_coordinates
    assert coords.shape == (N_NODES, 3)
    np.testing.assert_allclose(coords[2], [2, 2.5, 2.25])


def test_states_and_fields(tmp_path):
    disp = _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))

    np.testing.assert_allclose(d3.times, [0.0, 0.1])
    assert d3.global_data.shape == (N_STATES, NGLBV)
    np.testing.assert_allclose(d3.global_data[1], np.arange(NGLBV) + 100)

    np.testing.assert_allclose(d3.displacement, disp)
    np.testing.assert_allclose(d3.velocity, -disp)
    # acceleration was not written -> zero-filled with the right shape
    assert d3.acceleration.shape == (N_STATES, N_NODES, 3)
    assert not d3.acceleration.any()

    np.testing.assert_allclose(d3.node_coordinates_at(1), disp[1])
    assert d3.element_shell_data.shape == (N_STATES, N_SHELLS, NV2D)
    assert d3.element_solid_data.shape == (N_STATES, N_SOLIDS, NV3D)


def test_named_shell_fields(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.header.n_shell_layers == N_SHELL_LAYERS
    assert d3.header.has_element_strain

    # each element's raw block is [0, 1, 2, ...], so a decoded field equals its
    # column index. layer L stress starts at column 7*L; pstrain at 7*L + 6.
    stress = d3.shell_stress()
    assert stress.shape == (N_STATES, N_SHELLS, N_SHELL_LAYERS, 6)
    for layer in range(N_SHELL_LAYERS):
        np.testing.assert_allclose(stress[0, 0, layer], np.arange(6) + 7 * layer)
    pstrain = d3.shell_effective_plastic_strain()
    np.testing.assert_allclose(pstrain[0, 0], [6, 13, 20])

    # non-layer block starts at column 21: forces 21..28, thickness 29,
    # strain 32..43 (2x6), internal energy 44.
    np.testing.assert_allclose(d3.shell_thickness()[0, 0], 29)
    np.testing.assert_allclose(d3.shell_strain()[0, 0], np.arange(32, 44).reshape(2, 6))

    # layer selection
    np.testing.assert_allclose(d3.shell_stress(state=0, layer="top")[0], np.arange(6) + 14)
    np.testing.assert_allclose(d3.shell_stress(state=0, layer="bottom")[0], np.arange(6))
    assert d3.shell_stress(state=-1, layer=1).shape == (N_SHELLS, 6)


def test_named_solid_fields_and_von_mises(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))

    stress = d3.solid_stress(state=0, layer=0)
    assert stress.shape == (N_SOLIDS, 6)
    np.testing.assert_allclose(stress[0], np.arange(6))
    np.testing.assert_allclose(d3.solid_effective_plastic_strain(state=0, layer=0)[0], 6)
    # solid strain is the trailing 6 history vars -> columns 7..12
    np.testing.assert_allclose(d3.solid_strain(state=0, layer=0)[0], np.arange(7, 13))

    # von Mises of a pure hydrostatic tensor is zero; of (xx=1, rest 0) is 1.
    assert D3plot.von_mises(np.array([2, 2, 2, 0, 0, 0.0])) == pytest.approx(0.0)
    assert D3plot.von_mises(np.array([1, 0, 0, 0, 0, 0.0])) == pytest.approx(1.0)
    vm = d3.von_mises(d3.shell_stress(state=0))
    assert vm.shape == (N_SHELLS, N_SHELL_LAYERS)


def test_missing_field_raises(tmp_path):
    # a deck without the thickness (IOSHL4) flag must reject shell_thickness()
    h = _header(3)
    h[46] = 0                       # ioshl4 off -> no thickness / internal energy
    nv2d_no_extra = N_SHELL_LAYERS * (6 + 1) + 8 + 12
    h[33] = nv2d_no_extra
    from HBMToolbox.Tools import D3plotError as _Err
    # rebuild a matching state block for the narrower shell stride
    global NV2D
    saved = NV2D
    NV2D = nv2d_no_extra
    try:
        buf = h.tobytes() + _geometry() + _numbering() + _states(False)[0]
        (tmp_path / "d3plot").write_bytes(buf)
        d3 = D3plot(str(tmp_path / "d3plot"))
        with pytest.raises(_Err):
            d3.shell_thickness()
        # stress is still available
        assert d3.shell_stress().shape == (N_STATES, N_SHELLS, N_SHELL_LAYERS, 6)
    finally:
        NV2D = saved


def test_element_deletion_layout(tmp_path):
    # maxint <= -10000 flags an element-deletion table appended to each state;
    # the reader must include it in the per-state stride so states stay aligned.
    _write_d3plot(tmp_path / "d3plot", maxint=-10003, deletion=True)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.header.element_deletion
    assert d3.n_states == N_STATES
    np.testing.assert_allclose(d3.times, [0.0, 0.1])


def _write_with_flags(path, *, maxint: int, flags_by_state) -> None:
    """A d3plot whose states end in the given deletion flags (one row each)."""
    state_bytes, _ = _states(False)
    block = np.frombuffer(state_bytes, dtype="<f4").reshape(N_STATES, -1)
    flags = np.asarray(flags_by_state, dtype="<f4")
    block = np.hstack([block, flags])
    path.write_bytes(_header(maxint).tobytes() + _geometry() + _numbering()
                     + block.tobytes())


def test_element_alive_reads_the_deletion_table(tmp_path):
    # the table runs solids, thick shells, shells, beams -- beams last, unlike
    # the result blocks; state 1 deletes the second shell and the beam
    alive = [1, 1, 1, 1]                           # solid, shell, shell, beam
    gone = [1, 1, 0, 0]
    _write_with_flags(tmp_path / "d3plot", maxint=-10003,
                      flags_by_state=[alive, gone])
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.has_deletion
    np.testing.assert_array_equal(d3.element_alive("shell"), [[True, True], [True, False]])
    np.testing.assert_array_equal(d3.element_alive("shell", 1), [True, False])
    np.testing.assert_array_equal(d3.element_alive("beam", 1), [False])
    np.testing.assert_array_equal(d3.element_alive("solid", 1), [True])
    assert d3.element_alive("tshell", 0).shape == (0,)
    np.testing.assert_array_equal(d3.node_alive(1), [True] * N_NODES)
    with pytest.raises(KeyError):
        d3.element_alive("sph")


def test_element_alive_from_node_deletion(tmp_path):
    # MDLOPT = 1: a flag per node; an element goes with any of its nodes.
    # Node 5 (index 4) only belongs to the solid and the second shell.
    _write_with_flags(tmp_path / "d3plot", maxint=-3,
                      flags_by_state=[[1] * N_NODES, [1, 1, 1, 1, 0]])
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.header.node_deletion and d3.n_states == N_STATES
    np.testing.assert_array_equal(d3.node_alive(1), [True, True, True, True, False])
    np.testing.assert_array_equal(d3.element_alive("shell", 1), [True, False])
    np.testing.assert_array_equal(d3.element_alive("solid", 1), [False])
    np.testing.assert_array_equal(d3.element_alive("beam", 1), [True])
    np.testing.assert_array_equal(d3.element_alive("shell", 0), [True, True])


def test_without_a_deletion_table_everything_is_alive(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert not d3.has_deletion
    assert d3.element_alive("shell").shape == (N_STATES, N_SHELLS)
    assert d3.element_alive("shell").all() and d3.node_alive().all()


def test_split_family_is_stitched(tmp_path):
    # geometry + state 0 in the base file, state 1 in d3plot01: one logical read.
    disp = _states(False)[1]
    header_geom = _header(3).tobytes() + _geometry() + _numbering()
    state_bytes = _states(False)[0]
    wps_bytes = _words_per_state(False) * 4
    (tmp_path / "d3plot").write_bytes(header_geom + state_bytes[:wps_bytes])
    (tmp_path / "d3plot01").write_bytes(state_bytes[wps_bytes:])

    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.filelist == [str(tmp_path / "d3plot"), str(tmp_path / "d3plot01")]
    assert d3.n_states == N_STATES
    np.testing.assert_allclose(d3.displacement, disp)


def test_a_continuation_opens_the_whole_family(tmp_path):
    # Handed d3plot01, the reader resolves the base: the geometry and the
    # states before it live there, and d3plot02 after it.
    disp = _states(False)[1]
    header_geom = _header(3).tobytes() + _geometry() + _numbering()
    state_bytes = _states(False)[0]
    wps_bytes = _words_per_state(False) * 4
    (tmp_path / "d3plot").write_bytes(header_geom + state_bytes[:wps_bytes])
    (tmp_path / "d3plot01").write_bytes(state_bytes[wps_bytes:])

    d3 = D3plot(str(tmp_path / "d3plot01"))
    assert d3.filelist == [str(tmp_path / "d3plot"), str(tmp_path / "d3plot01")]
    np.testing.assert_allclose(d3.displacement, disp)


def test_a_family_base_may_end_in_digits(tmp_path):
    from HBMToolbox.Tools.d3plot import _family_files

    for name in ("crash2", "crash201", "crash202"):
        (tmp_path / name).touch()
    family = [str(tmp_path / n) for n in ("crash2", "crash201", "crash202")]
    assert _family_files(str(tmp_path / "crash2")) == family
    assert _family_files(str(tmp_path / "crash202")) == family
    # a continuation whose base is gone is read on its own
    (tmp_path / "crash2").unlink()
    assert _family_files(str(tmp_path / "crash201")) == [str(tmp_path / "crash201")]


def test_split_family_with_padding(tmp_path):
    # LS-DYNA zero-pads every file to a 512-word block and never splits a state
    # across files. Concatenating raw would misalign every state after the first
    # file, so the padding must be stripped per file.
    state_bytes, disp = _states(False)
    wps_bytes = _words_per_state(False) * 4
    blk = 512 * 4

    def pad(b):
        return b + b"\x00" * ((-len(b)) % blk)

    header_geom = _header(3).tobytes() + _geometry() + _numbering()
    # file 0: geometry + state 0 (+ padding); file 1: state 1 (+ padding)
    (tmp_path / "d3plot").write_bytes(pad(header_geom + state_bytes[:wps_bytes]))
    (tmp_path / "d3plot01").write_bytes(pad(state_bytes[wps_bytes:]))

    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.n_states == N_STATES                 # padding did not add phantom states
    np.testing.assert_allclose(d3.displacement, disp)   # states stay aligned
    np.testing.assert_allclose(d3.times, [0.0, 0.1])


def test_single_file_trailing_padding(tmp_path):
    # a single file padded to a block boundary must not read the zero padding as
    # an extra (all-zero) state.
    state_bytes, disp = _states(False)
    buf = _header(3).tobytes() + _geometry() + _numbering() + state_bytes
    (tmp_path / "d3plot").write_bytes(buf + b"\x00" * (512 * 4))
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.n_states == N_STATES
    np.testing.assert_allclose(d3.displacement, disp)


def test_to_deck_reconstructs_mesh(tmp_path):
    # A d3plot with no companion keyword deck can rebuild one from its own mesh:
    # nodes (with user ids and reference coords), parts and shell/solid elements.
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    deck = d3.to_deck()

    assert deck.get_nodes() == {
        11: [0.0, 0.5, 0.25], 22: [1.0, 1.5, 1.25], 33: [2.0, 2.5, 2.25],
        44: [3.0, 3.5, 3.25], 55: [4.0, 4.5, 4.25]}
    assert sorted(deck.get_parts()) == PART_IDS
    # connectivity comes back as user node ids (mapped from the 0-based indexes)
    assert deck.get_elements("shell") == {3001: [11, 22, 33, 44], 3002: [22, 33, 44, 55]}
    assert deck.get_elements("solid") == {1001: [11, 22, 33, 44, 55, 11, 22, 33]}
    assert deck.get_element_part_id(3001) == 300
    assert deck.get_element_part_id(1001) == 100


def test_to_deck_parts_filter(tmp_path):
    # Restricting to a part id keeps only that part and its elements.
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    deck = d3.to_deck(parts=[300])
    assert sorted(deck.get_parts()) == [300]
    assert set(deck.get_elements("shell")) == {3001, 3002}
    assert deck.get_elements("solid") == {}


def test_to_deck_leaves_the_beams_out_unless_asked(tmp_path):
    # The beam block holds discrete elements and seatbelts as well, nothing
    # telling them apart: asked for, they all come back as beams on N1, N2.
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.to_deck().get_elements("beam") == {}
    deck = d3.to_deck(beams=True)
    assert deck.get_elements("beam") == {2001: [11, 22]}
    assert deck.get_element_part_id(2001) == 200
    assert d3.to_deck(parts=[300], beams=True).get_elements("beam") == {}
    assert d3.to_deck(parts=[200], beams=True).get_elements("beam") == {2001: [11, 22]}


def test_to_deck_drops_a_beam_whose_end_is_no_node(tmp_path):
    # A spring to ground has no second node; there is nothing to draw it to.
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    d3.element_beam_node_indexes = d3.element_beam_node_indexes.copy()
    d3.element_beam_node_indexes[0, 1] = -1
    assert d3.to_deck(beams=True).get_elements("beam") == {}


def test_to_deck_surfaces_and_exports(tmp_path):
    # End-to-end: the deck a d3plot builds surfaces and exports like any other,
    # and the d3plot states stamp onto it by node id to animate the result.
    from HBMToolbox.Tools import SurfaceMesh, export_usd

    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    deck = d3.to_deck()

    mesh = SurfaceMesh.from_deck(deck)
    assert mesh.n_faces > 0
    # every surface node id is one of the d3plot's, so deformation matches by id
    assert set(mesh.node_ids.tolist()) <= set(d3.node_ids.tolist())

    states = [(d3.node_ids, d3.node_coordinates_at(s)) for s in range(d3.n_states)]
    out = export_usd(deck, tmp_path / "out.usdc", states=states, times=d3.times, mesh=mesh)
    assert out.exists() and out.stat().st_size > 0


def test_rejects_unsupported_and_missing(tmp_path):
    with pytest.raises(D3plotError):
        D3plot(str(tmp_path / "does_not_exist"))

    # SPH nodes present (nmsph != 0) -> rejected rather than mis-read
    h = _header(3)
    h[37] = 4
    (tmp_path / "d3plot").write_bytes(
        h.tobytes() + _geometry() + _numbering() + _states(False)[0])
    with pytest.raises(D3plotError):
        D3plot(str(tmp_path / "d3plot"))


# --- the family, and what reading it costs -----------------------------------

def test_a_split_family_reads_as_one_database(tmp_path):
    """Two members, padded, must give exactly what one unsplit file gives."""
    single_dir, split_dir = tmp_path / "single", tmp_path / "split"
    single_dir.mkdir()
    split_dir.mkdir()
    disp = _write_d3plot(single_dir / "d3plot")
    disp_split = _write_split_d3plot(split_dir / "d3plot")
    np.testing.assert_array_equal(disp, disp_split)

    one = D3plot(str(single_dir / "d3plot"))
    many = D3plot(str(split_dir / "d3plot"))

    assert len(many.filelist) == 2
    assert many.n_states == one.n_states == N_STATES
    np.testing.assert_array_equal(many.times, one.times)
    np.testing.assert_array_equal(many.displacement, one.displacement)
    np.testing.assert_array_equal(many.velocity, one.velocity)
    np.testing.assert_array_equal(many.global_data, one.global_data)
    np.testing.assert_array_equal(many.element_shell_data, one.element_shell_data)
    np.testing.assert_array_equal(many.node_coordinates_at(-1),
                                  one.node_coordinates_at(-1))


def test_a_field_reads_only_its_own_columns(tmp_path):
    """A state field is a strided view of the map, not a copy of the database.

    This is what keeps opening a multi-GB family cheap: ``times`` is one word
    per state, and asking for it must not drag the element results in behind it.
    """
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))

    # one run, so every field is a view straight into the mapped file
    assert len(d3._runs) == 1
    assert d3._state_columns(0, 1).base is not None
    assert d3.displacement.base is not None
    # and the time vector really is one column of the state matrix
    np.testing.assert_allclose(d3.times, [0.0, 0.1], rtol=1e-6)


def test_the_maps_can_be_released(tmp_path):
    """close() (and the context manager) let go of the files."""
    _write_d3plot(tmp_path / "d3plot")
    with D3plot(str(tmp_path / "d3plot")) as d3:
        assert d3.n_states == N_STATES
        assert d3._maps
        maps = list(d3._maps)
        # Cached decoded fields also hold views into the maps.
        d3.shell_stress()
        d3.solid_stress()
    assert not d3._maps
    assert all(m.closed for m in maps)

    d3 = D3plot(str(tmp_path / "d3plot"))
    d3.close()
    assert not d3._maps
    d3.close()                       # idempotent


def test_close_can_retry_after_a_callers_view_is_released(tmp_path):
    _write_split_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    maps = list(d3._maps)
    coords = d3.node_coordinates
    expected = coords.copy()
    d3.close()
    assert not maps[0].closed
    assert maps[1].closed
    assert d3._maps == [maps[0]]
    np.testing.assert_array_equal(coords, expected)
    del coords
    d3.close()
    assert all(m.closed for m in maps)
    assert not d3._maps


def test_one_split_state_is_a_view_into_its_member(tmp_path):
    expected = _write_split_d3plot(tmp_path / "d3plot")
    with D3plot(str(tmp_path / "d3plot")) as d3:
        for state in (0, 1, -1, -2):
            xyz = d3.node_coordinates_at(state)
            np.testing.assert_array_equal(xyz, expected[state])
            member = np.frombuffer(d3._maps[state], dtype=d3.header.ftype)
            assert np.shares_memory(xyz, member), "one frame must not copy all states"
        for invalid in (-3, 2):
            with pytest.raises(IndexError):
                d3.node_coordinates_at(invalid)


def test_an_empty_member_is_reported(tmp_path):
    """A zero-length file is a truncated run, not something to read past."""
    (tmp_path / "d3plot").write_bytes(b"")
    with pytest.raises(D3plotError, match="empty"):
        D3plot(str(tmp_path / "d3plot"))


def _write_d3plot_with_material_section(path, *, n_materials: int) -> None:
    """The same database, but with ndim=5 so it carries a material section.

    ``n_materials`` is NUMMAT as written into that section. It is normally equal
    to the header's part count, and the two are deliberately allowed to differ
    here: NUMMAT is what sizes the block, and the block sits *ahead* of the node
    coordinates, so taking the count from anywhere else shifts the whole file.
    """
    header = _header(3)
    header[15] = 5                    # ndim 5 -> unpacked + material section
    # NUMRBE, NUMMAT, then NUMMAT material-type flags (20 = rigid).
    section = np.array([0, n_materials] + [1] * n_materials, dtype="<i4")
    state_bytes, _ = _states(False)
    path.write_bytes(header.tobytes() + section.tobytes() + _geometry()
                     + _numbering() + state_bytes)


def test_material_section_is_sized_by_its_own_nummat(tmp_path) -> None:
    # NUMMAT was ignored and the header's part count used in its place, so a file
    # where they differ had its coordinates (and everything after) read from the
    # wrong offset.
    path = tmp_path / "d3plot"
    _write_d3plot_with_material_section(path, n_materials=N_PARTS + 2)

    with D3plot(str(path)) as d3:
        assert d3.header.n_materials == N_PARTS + 2
        assert len(d3.arrays["part_material_type"]) == N_PARTS + 2
        # the giveaway that the block was sized right: everything after it lands
        assert d3.node_ids.tolist() == NODE_IDS
        assert d3.node_coordinates[1].tolist() == pytest.approx([1.0, 1.5, 1.25])
        assert d3.element_shell_ids.tolist() == SHELL_IDS
        assert d3.n_states == N_STATES


def test_a_material_section_that_cannot_fit_is_reported(tmp_path) -> None:
    path = tmp_path / "d3plot"
    _write_d3plot_with_material_section(path, n_materials=N_PARTS)
    buf = bytearray(path.read_bytes())
    words = np.frombuffer(buf, dtype="<i4")
    nummat_word = 64 + 1                       # NUMRBE, then NUMMAT
    words = words.copy()
    words[nummat_word] = 10 ** 8               # far past the end of the file
    path.write_bytes(words.tobytes())

    with pytest.raises(D3plotError, match="does not fit"):
        D3plot(str(path))


def test_a_vertex_with_no_result_is_told_apart_from_zero_strain(tmp_path):
    from HBMToolbox.Tools import SurfaceMesh, nodal_max_principal_strain

    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    # the second face's element (id 9999) is not in the results: vertex 3 only
    # touches that face, so nothing reaches it
    mesh = SurfaceMesh(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
        node_ids=np.array([11, 22, 33, 44]),
        faces=[(0, 1, 2), (1, 2, 3)],
        face_pid=np.array([300, 300]),
        face_eid=np.array([SHELL_IDS[0], 9999]),
        face_kind=np.array([SurfaceMesh.SHELL, SurfaceMesh.SHELL], dtype=np.int8))
    fields, covered = nodal_max_principal_strain(mesh, d3, with_coverage=True)
    assert covered.tolist() == [True, True, True, False]
    assert fields[0][3] == 0.0                   # the number alone cannot say


def test_a_last_state_ending_in_zeros_is_still_a_state(tmp_path):
    """The member's data ends at its last non-zero byte, padding after; a last
    state whose own trailing words are zero -- an unloaded shell's energy --
    was rounded away with the padding."""
    state_bytes, disp = _states(False)
    block = np.frombuffer(state_bytes, "<f4").copy().reshape(N_STATES, -1)
    block[-1, -5:] = 0.0
    head = _header(3).tobytes() + _geometry() + _numbering()
    (tmp_path / "d3plot").write_bytes(head + block.tobytes() + b"\0" * (512 * 4))

    with D3plot(str(tmp_path / "d3plot")) as d3:
        assert d3.n_states == N_STATES
        np.testing.assert_allclose(d3.displacement, disp)


def test_the_end_marker_after_the_last_state_is_not_a_state(tmp_path):
    state_bytes, _ = _states(False)
    marker = np.array([-999999.0], dtype="<f4").tobytes()
    head = _header(3).tobytes() + _geometry() + _numbering()
    (tmp_path / "d3plot").write_bytes(head + state_bytes + marker + b"\0" * (512 * 4))

    with D3plot(str(tmp_path / "d3plot")) as d3:
        assert d3.n_states == N_STATES


def test_a_family_past_ninety_nine_members_is_in_numeric_order(tmp_path):
    from HBMToolbox.Tools.d3plot import _family_files

    names = ["d3plot", "d3plot01", "d3plot10", "d3plot11", "d3plot99", "d3plot100"]
    for name in names:
        (tmp_path / name).touch()
    family = [str(tmp_path / n) for n in names]
    assert _family_files(str(tmp_path / "d3plot")) == family
    assert _family_files(str(tmp_path / "d3plot*")) == family


def test_a_scalar_field_over_six_layers_drops_the_layer_axis():
    """Whether the last axis is a tensor's was read off its length, and six
    integration points have that length too."""
    scalar = np.arange(4 * 6).reshape(4, 6)          # (n_shells, n_layers)
    assert D3plot._select_layer(scalar, "top", tensor=False).tolist() == [5, 11, 17, 23]
    tensor = np.zeros((4, 6, 6))                     # (n_shells, n_layers, 6)
    assert D3plot._select_layer(tensor, "top", tensor=True).shape == (4, 6)


def test_rigid_shells_have_no_row_in_the_shell_fields(tmp_path):
    """Rigid shells are left out of the state block: the fields' rows are the
    shells with state data, and the strain field matches them by those ids."""
    from HBMToolbox.Tools.strain_field import _element_strain

    header = _header(3)
    header[15] = 5                                   # material section follows
    section = np.array([0, N_PARTS, 1, 1, 20], dtype="<i4")   # part 300 rigid
    coords = np.array([[i, i + 0.5, i + 0.25] for i in range(N_NODES)], dtype="<f4")
    conn = np.array(SOLID_CONN + [1] + BEAM_CONN + [2]
                    + SHELL_CONN[0] + [3] + SHELL_CONN[1] + [2], dtype="<i4")
    wps = _words_per_state(False) - NV2D             # one shell has state data
    block = np.zeros((N_STATES, wps), dtype="<f4")
    block[:, 0] = [0.0, 0.1]
    block[:, -NV2D:] = np.arange(NV2D)
    (tmp_path / "d3plot").write_bytes(header.tobytes() + section.tobytes()
                                      + coords.tobytes() + conn.tobytes()
                                      + _numbering() + block.tobytes())

    with D3plot(str(tmp_path / "d3plot")) as d3:
        assert d3.n_states == N_STATES
        assert d3.element_shell_has_state.tolist() == [False, True]
        assert d3.shell_strain().shape == (N_STATES, 1, 2, 6)
        # one part id per row of the shell data: the rigid shell's is left out
        assert len(d3.part_id_of_state_index("shell")) == d3.element_shell_data.shape[1]
        strain, ids = _element_strain(d3, "shell")
        assert len(strain[0]) == len(ids) and ids.tolist() == [3002]


# --- a run still going: refresh ----------------------------------------------

def _state_rows(times) -> bytes:
    """Whole states at *times*: the template state with its time column set,
    and its displacement shifted by the time, so each state reads apart."""
    wps = _words_per_state(False)
    template = np.frombuffer(_states(False)[0], dtype="<f4").reshape(N_STATES, wps)[1]
    rows = np.repeat(template[None, :], len(times), axis=0).copy()
    rows[:, 0] = times
    rows[:, 1 + NGLBV:1 + NGLBV + 3 * N_NODES] += np.asarray(times, "<f4")[:, None]
    return rows.tobytes()


def _start_run(path, times) -> None:
    path.write_bytes(_header(3).tobytes() + _geometry() + _numbering()
                     + _state_rows(times))


def test_refresh_takes_in_the_states_a_running_job_appends(tmp_path):
    path = tmp_path / "d3plot"
    _start_run(path, [0.0])
    d3 = D3plot(str(path))
    assert d3.n_states == 1
    assert d3.refresh() == 0                           # nothing new yet
    first = d3.node_coordinates.copy()

    with open(path, "ab") as fh:                       # LS-DYNA writes two more
        fh.write(_state_rows([0.1, 0.2]))
    assert d3.refresh() == 2
    assert d3.n_states == 3
    np.testing.assert_allclose(d3.times, [0.0, 0.1, 0.2], rtol=1e-6)
    # the geometry read before is still readable, from the map it views
    np.testing.assert_array_equal(d3.node_coordinates, first)
    np.testing.assert_allclose(d3.read_node_coordinates(2) - d3.read_node_coordinates(1),
                               0.1, atol=1e-3)

    # the next member of the family: first created empty, then written
    member = tmp_path / "d3plot01"
    member.write_bytes(b"")
    assert d3.refresh() == 0
    member.write_bytes(_state_rows([0.3, 0.4]))
    assert d3.refresh() == 2
    np.testing.assert_allclose(d3.times, [0.0, 0.1, 0.2, 0.3, 0.4], rtol=1e-6)
    d3.close()


def test_a_state_still_being_written_is_left_for_the_next_refresh(tmp_path):
    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1])
    d3 = D3plot(str(path))
    whole = _state_rows([0.2])
    with open(path, "ab") as fh:
        fh.write(whole[:len(whole) // 2])              # half of it on disk
    assert d3.refresh() == 0
    with open(path, "ab") as fh:
        fh.write(whole[len(whole) // 2:])
    assert d3.refresh() == 1
    d3.close()


def test_a_last_state_whose_time_does_not_follow_on_is_not_counted(tmp_path):
    # written as far as its size, but its time is not past the one before:
    # what a state whose time word is not there yet looks like
    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1, 0.0])
    with D3plot(str(path)) as d3:
        assert d3.n_states == 2


def test_a_last_state_at_the_same_time_as_the_one_before_is_kept(tmp_path):
    # a finished run may end on a state at its last output's time
    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1, 0.1])
    with D3plot(str(path)) as d3:
        assert d3.n_states == 3


def test_a_run_truncated_under_its_last_state_is_said_not_crashed_on(tmp_path):
    """The last state read lies past the end the file has now: read through
    the old map, that is a SIGBUS that ends the process, not an exception."""
    from HBMToolbox.Tools import D3plotRestarted

    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1, 0.2, 0.3])
    d3 = D3plot(str(path))
    _start_run(path, [0.0])
    with pytest.raises(D3plotRestarted):
        d3.refresh()


def test_a_refresh_that_fails_leaves_the_reader_as_it_was(tmp_path):
    from HBMToolbox.Tools import D3plotRestarted

    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1])
    member = tmp_path / "d3plot01"
    member.write_bytes(_state_rows([0.2]))
    d3 = D3plot(str(path))
    before = (d3.n_states, list(d3.filelist), list(d3._runs))
    _start_run(path, [0.0, 0.05])                    # begun again: other times
    with open(path, "ab") as fh:
        fh.write(_state_rows([0.1, 0.15]))           # and longer than before
    with pytest.raises(D3plotRestarted):
        d3.refresh()
    assert (d3.n_states, d3.filelist, d3._runs) == before
    assert d3.read_node_coordinates(2).shape == (N_NODES, 3)   # still readable
    d3.close()


def test_an_empty_member_at_open_is_left_for_refresh(tmp_path):
    path = tmp_path / "d3plot"
    _start_run(path, [0.0])
    (tmp_path / "d3plot01").write_bytes(b"")
    with D3plot(str(path)) as d3:
        assert d3.filelist == [str(path)] and d3.n_states == 1


@pytest.mark.parametrize("how", ["shorter", "member gone", "other times"])
def test_refresh_says_when_the_run_was_started_again(tmp_path, how):
    from HBMToolbox.Tools import D3plotRestarted

    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1])
    member = tmp_path / "d3plot01"
    member.write_bytes(_state_rows([0.2]))
    d3 = D3plot(str(path))
    assert d3.n_states == 3
    if how == "shorter":
        _start_run(path, [0.0])                        # the run begun again
    elif how == "member gone":
        member.unlink()
    else:
        _start_run(path, [0.0, 0.05])                  # same size, other states
        with open(path, "ab") as fh:
            fh.write(_state_rows([0.1]))
    with pytest.raises(D3plotRestarted):
        d3.refresh()


def test_the_state_cache_grows_with_the_reader_and_keeps_what_it_has(tmp_path):
    from HBMToolbox.Tools import StateCache

    path = tmp_path / "d3plot"
    _start_run(path, [0.0, 0.1])
    d3 = D3plot(str(path))
    cache = StateCache(d3)
    cache.start()
    assert cache.wait(5) and cache.kept == 2
    kept = cache.get(1)[0]

    with open(path, "ab") as fh:
        fh.write(_state_rows([0.2, 0.3]))
    d3.refresh()
    assert cache.grow() == 2
    assert cache.n_states == 4
    assert cache.wait(5) and cache.kept == 4           # read on, by itself
    assert cache.get(1)[0] is kept                     # what it had, not read again
    np.testing.assert_allclose(cache.get(3)[0] - cache.get(1)[0], 0.2, atol=1e-3)
    assert cache.grow() == 0
    cache.stop()
    d3.close()


# --- to_deck's array path against the tuple-based Deck methods -----------------


def _tuple_deck(d3, parts=None, beams=False):
    """The deck the way ``to_deck`` built it before the array path: per-element
    tuples through ``add_element_shells`` / ``_solids`` / ``_beams``."""
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword
    from HBMToolbox.DynaParser.model.deck import Deck

    wanted = None if parts is None else {int(p) for p in parts}
    deck = Deck()
    deck.add(NodeKeyword.from_arrays(d3.node_ids, np.asarray(d3.node_coordinates, float)))
    for pid in d3.part_ids.tolist():
        if wanted is None or pid in wanted:
            deck.add_part(int(pid), d3.part_titles.get(int(pid), ""))
    for kind, adder in (("shell", deck.add_element_shells),
                        ("solid", deck.add_element_solids)):
        conn = getattr(d3, f"element_{kind}_node_indexes")
        eids = getattr(d3, f"element_{kind}_ids")
        pids = d3.part_ids[getattr(d3, f"element_{kind}_part_indexes")]
        rows = d3.node_ids[conn]
        entries = [(int(e), int(p), r) for e, p, r
                   in zip(eids.tolist(), pids.tolist(), rows.tolist(), strict=True)
                   if wanted is None or p in wanted]
        if entries:
            adder(entries)
    if beams:
        ends = d3.element_beam_node_indexes[:, :2]
        pids = d3.part_ids[d3.element_beam_part_indexes]
        keep = ((ends >= 0) & (ends < len(d3.node_ids))).all(axis=1)
        entries = [(int(e), int(p), r) for e, p, r, k
                   in zip(d3.element_beam_ids.tolist(), pids.tolist(),
                          d3.node_ids[ends].tolist(), keep.tolist(), strict=True)
                   if k and (wanted is None or p in wanted)]
        if entries:
            deck.add_element_beams(entries)
    return deck


def _assert_same_decks(a, b):
    ka, kb = list(a), list(b)
    assert [k.name for k in ka] == [k.name for k in kb]
    for x, y in zip(ka, kb, strict=True):
        cx = getattr(getattr(x, "table", None), "columns", None)
        cy = getattr(getattr(y, "table", None), "columns", None)
        assert (cx is None) == (cy is None)
        if cx is not None:
            assert list(cx) == list(cy)
            for name in cx:
                assert cx[name].dtype == cy[name].dtype
                np.testing.assert_array_equal(cx[name], cy[name])
        assert getattr(x, "title", None) == getattr(y, "title", None)


@pytest.mark.parametrize("parts", [None, [300], [100, 200], [999]])
def test_to_deck_arrays_equal_the_tuple_build(tmp_path, parts):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    _assert_same_decks(d3.to_deck(parts=parts, beams=True),
                       _tuple_deck(d3, parts, beams=True))
    _assert_same_decks(d3.to_deck(parts=parts), _tuple_deck(d3, parts))


def test_to_deck_arrays_keep_degenerate_tris_and_tets(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    d3.element_shell_node_indexes = np.array([[0, 1, 2, 2], [1, 2, 3, 4]])
    d3.element_solid_node_indexes = np.array([[0, 1, 2, 3, 3, 3, 3, 3]])
    deck = d3.to_deck()
    assert deck.get_elements("shell")[3001] == [11, 22, 33, 33]
    assert deck.get_elements("solid")[1001] == [11, 22, 33, 44, 44, 44, 44, 44]
    _assert_same_decks(deck, _tuple_deck(d3))


@pytest.mark.parametrize("zeros", [100, 8 * 1024, 8 * 1024 + 1, 40 * 1024,
                                   (1 << 20) + 100, 3 * (1 << 20) + 5])
def test_real_end_scans_past_the_first_small_chunk(tmp_path, zeros):
    d3 = D3plot.__new__(D3plot)
    data = b"\x01" * 10 + b"\x00" * 7 + b"\x02" + b"\x00" * zeros
    assert d3._real_end(data, 0, len(data)) == 18
    assert d3._real_end(data, 20, len(data)) == 20          # all-zero region
    assert d3._real_end(data, 0, 10) == 10
    assert d3._real_end(b"\x00" * zeros, 0, zeros) == 0


# --- the title section ---------------------------------------------------------

_EOF = np.float32(-999999.0).tobytes()
TITLES = {100: "HEAD", 200: "PELVIS", 300: "TIBIA"}


def _title_section(ids=None, names=None, *, lead_eof: bool = True) -> bytes:
    """``EOF, 90001, count, (id, 72-byte title) x count, EOF``."""
    ids = list(TITLES) if ids is None else ids
    names = list(TITLES.values()) if names is None else names
    out = _EOF if lead_eof else b""
    out += np.array([90001, len(ids)], dtype="<i4").tobytes()
    for i, name in zip(ids, names, strict=True):
        out += np.array([i], dtype="<i4").tobytes() + name.encode().ljust(72, b"\0")
    return out + _EOF


def _write_titled(path, *, titles: bytes | None, nsort_neg: bool = False,
                  narbs_counts_pointers: bool = True, nel48: int = 0,
                  between: bytes = b"", split: bool = False):
    """A d3plot with ``titles`` after the numbering (and what lies in between).

    ``nsort_neg`` writes the 16-word numbering header, ``narbs_counts_pointers``
    says whether header word 39 counts its six extra words; ``nel48`` writes the
    extra-connectivity block of that many 8-node shells (5 words each);
    ``split`` leaves every state to ``d3plot01``.
    """
    head = _header(3)
    numbering = _numbering()
    if nsort_neg:
        raw = np.frombuffer(numbering, dtype="<i4")
        pointers = np.array([0, 0, 0, 0, 0, N_PARTS], dtype="<i4")
        numbering = np.concatenate([[-1], raw[1:10], pointers, raw[10:]]).astype("<i4").tobytes()
        if narbs_counts_pointers:
            head[39] += 6
    extra = b""
    if nel48:
        head[55] = nel48
        extra = np.arange(5 * nel48, dtype="<i4").tobytes()
    state_bytes, disp = _states(False)
    pad = b"\x00" * (512 * 4)
    section = titles if titles is not None else b""
    first = (head.tobytes() + _geometry() + numbering + extra + between + section)
    if split:
        path.write_bytes(first + pad)
        path.with_name(path.name + "01").write_bytes(state_bytes + pad)
    else:
        path.write_bytes(first + state_bytes)
    return disp


def _assert_states(d3, disp):
    assert d3.n_states == N_STATES
    np.testing.assert_allclose(d3.times, [0.0, 0.1], atol=1e-6)
    np.testing.assert_array_equal(d3.displacement, disp)


def test_titles_are_read_where_the_numbering_ends(tmp_path):
    disp = _write_titled(tmp_path / "d3plot", titles=_title_section())
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == TITLES
    _assert_states(d3, disp)


@pytest.mark.parametrize("counts_pointers", [True, False])
def test_titles_follow_a_numbering_with_material_pointers(tmp_path, counts_pointers):
    """nsort < 0 puts six more words in the numbering header; narbs may or may not count them."""
    disp = _write_titled(tmp_path / "d3plot", titles=_title_section(), nsort_neg=True,
                         narbs_counts_pointers=counts_pointers)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_ids.tolist() == PART_IDS
    assert d3.part_titles == TITLES
    _assert_states(d3, disp)


def test_titles_keyed_by_internal_part_number_get_the_user_ids(tmp_path):
    """Some files (nsort < 0) key the titles 1..nmmat, in the order of the part ids."""
    names = list(TITLES.values())
    section = _title_section(ids=[1, 2, 3], names=names)
    disp = _write_titled(tmp_path / "d3plot", titles=section, nsort_neg=True)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == dict(zip(PART_IDS, names, strict=True))
    assert {kw.pid: kw.title for kw in d3.to_deck().parts} == d3.part_titles
    _assert_states(d3, disp)


def test_titles_keyed_by_internal_part_number_are_found_by_search(tmp_path):
    section = _title_section(ids=[3, 1], names=["C", "A"])
    _write_titled(tmp_path / "d3plot", titles=section, split=True,
                  between=np.arange(7, 14, dtype="<i4").tobytes())
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == {PART_IDS[2]: "C", PART_IDS[0]: "A"}


def test_titles_follow_the_extra_connectivity_of_eight_node_shells(tmp_path):
    disp = _write_titled(tmp_path / "d3plot", titles=_title_section(), nel48=2)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.header.n_extra_connectivity_words == 10
    assert d3.part_titles == TITLES
    _assert_states(d3, disp)


def test_states_follow_the_extra_connectivity_when_there_are_no_titles(tmp_path):
    disp = _write_titled(tmp_path / "d3plot", titles=None, nel48=2)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == {}
    _assert_states(d3, disp)


def test_titles_are_found_in_a_geometry_only_base_file_by_search(tmp_path):
    """States in d3plot01, an unknown block ahead of the titles: searched for."""
    disp = _write_titled(tmp_path / "d3plot", titles=_title_section(), split=True,
                         between=np.arange(7, 14, dtype="<i4").tobytes())
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == TITLES
    _assert_states(d3, disp)
    assert d3._state_start * 4 == (tmp_path / "d3plot").stat().st_size - 512 * 4
    d3.refresh()
    _assert_states(d3, disp)


def test_titles_are_found_by_search_in_a_file_that_holds_the_states(tmp_path):
    disp = _write_titled(tmp_path / "d3plot", titles=_title_section(),
                         between=np.arange(7, 14, dtype="<i4").tobytes())
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == TITLES
    _assert_states(d3, disp)


@pytest.mark.parametrize("split", [False, True])
def test_a_file_without_titles_has_none_and_its_states(tmp_path, split):
    disp = _write_titled(tmp_path / "d3plot", titles=None, split=split)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == {}
    _assert_states(d3, disp)


def test_a_marker_before_ids_that_are_no_parts_is_not_a_title_section(tmp_path):
    fake = _title_section(ids=[7, 8], names=["NOT", "PARTS"])
    _write_titled(tmp_path / "d3plot", titles=None, split=True,
                  between=np.arange(7, 14, dtype="<i4").tobytes() + fake)
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert d3.part_titles == {}
    # nothing found: the states start where they did before the search existed
    # (the junk block is not a section, and the member after it is read as ever)
    assert d3._state_start == 64 + 3 * N_NODES + 9 * N_SOLIDS + 6 * N_BEAMS + 5 * N_SHELLS + 28


# -- d3plot_field: a quantity of one state, per element -------------------------------

def test_a_stress_field_is_von_mises_per_element(tmp_path):
    from HBMToolbox.Tools import d3plot_field

    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    field = d3plot_field(d3, "von_mises", 1)
    assert set(field.families) == {"shell", "solid"}
    eids, values = field.families["solid"]
    np.testing.assert_array_equal(eids, SOLID_IDS)
    np.testing.assert_allclose(values, [D3plot.von_mises(np.arange(6.0))])
    eids, values = field.families["shell"]
    np.testing.assert_array_equal(eids, SHELL_IDS)
    # every shell layer carries the ramp at its own offset: layer k's stress
    # is 7k .. 7k+5, so "max" is the top layer and "bottom" the first
    top = D3plot.von_mises(np.arange(14.0, 20.0))
    np.testing.assert_allclose(values, [top, top])
    bottom = d3plot_field(d3, "von_mises", 1, layer="bottom")
    np.testing.assert_allclose(bottom.families["shell"][1],
                               [D3plot.von_mises(np.arange(6.0))] * 2)
    assert "bottom" in bottom.name and field.unit == "stress"


def test_a_single_state_read_matches_the_all_states_one(tmp_path):
    _write_split_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    np.testing.assert_array_equal(d3.shell_stress(1), d3.shell_stress()[1])
    np.testing.assert_array_equal(d3.solid_effective_plastic_strain(0),
                                  d3.solid_effective_plastic_strain()[0])
    np.testing.assert_array_equal(d3.node_velocity_at(1), d3.velocity[1])


def test_a_nodal_field_is_the_mean_over_the_elements_nodes(tmp_path):
    from HBMToolbox.Tools import d3plot_field

    disp = _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    field = d3plot_field(d3, "displacement", 1)
    assert set(field.families) == {"shell", "solid", "beam"}
    moved = np.linalg.norm(disp[1] - d3.node_coordinates, axis=1)
    np.testing.assert_allclose(field.families["shell"][1],
                               [moved[[0, 1, 2, 3]].mean(), moved[[1, 2, 3, 4]].mean()])
    np.testing.assert_allclose(field.families["beam"][1], [moved[[0, 1]].mean()])
    speed = d3plot_field(d3, "velocity", 1).families["solid"][1]
    vel = np.linalg.norm(disp[1], axis=1)                  # velocity = -disp
    np.testing.assert_allclose(speed, [vel[np.array(SOLID_CONN) - 1].mean()], rtol=1e-6)


def test_a_deleted_element_has_no_value_and_keeps_its_peak(tmp_path):
    from HBMToolbox.Tools import d3plot_field, d3plot_peak_field

    _write_with_flags(tmp_path / "d3plot", maxint=-10003,
                      flags_by_state=[[1, 1, 1, 1], [1, 1, 0, 0]])
    d3 = D3plot(str(tmp_path / "d3plot"))
    values = d3plot_field(d3, "displacement", 1).families["shell"][1]
    assert np.isfinite(values[0]) and np.isnan(values[1])
    peak = d3plot_peak_field(d3, "displacement")
    first = d3plot_field(d3, "displacement", 0).families["shell"][1]
    np.testing.assert_allclose(peak.families["shell"][1], [values[0], first[1]])
    assert peak.name.startswith("peak ")
    seen = []
    d3plot_peak_field(d3, "displacement", progress=lambda d, t: seen.append(d) or False)
    assert seen == [1]


def test_an_unwritten_or_unknown_quantity(tmp_path):
    from HBMToolbox.Tools import d3plot_field

    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    assert "solid" not in d3plot_field(d3, "thickness", 0).families
    with pytest.raises(ValueError):
        d3plot_field(d3, "pressure", 0)


# -- d3plot_run_distance: two runs of one mesh --------------------------------------------

def _write_shifted_run(path, shift, *, deletion: bool = False, gone=()) -> None:
    """The synthetic database with every node moved by ``shift`` from state 0 on
    (and, with ``deletion``, the elements in ``gone`` deleted in the last state)."""
    state_bytes, _ = _states(deletion)
    block = np.frombuffer(state_bytes, dtype="<f4").reshape(N_STATES, -1).copy()
    first = 1 + NGLBV
    disp = block[:, first:first + 3 * N_NODES].reshape(N_STATES, N_NODES, 3)
    disp += np.asarray(shift, dtype="<f4")
    if deletion:
        tail = block[:, -(N_SOLIDS + N_BEAMS + N_SHELLS):]
        for k in gone:                              # solid, then beam, then shells
            tail[N_STATES - 1, k] = 0.0
    path.write_bytes(_header(-10003 if deletion else 3).tobytes() + _geometry()
                     + _numbering() + block.tobytes())


def test_run_distance_is_the_gap_per_element(tmp_path) -> None:
    from HBMToolbox.Tools import d3plot_run_distance

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _write_d3plot(tmp_path / "a" / "d3plot")
    _write_shifted_run(tmp_path / "b" / "d3plot", (3.0, 4.0, 0.0))
    with D3plot(str(tmp_path / "a" / "d3plot")) as a, D3plot(str(tmp_path / "b" / "d3plot")) as b:
        field = d3plot_run_distance(a, 1, b)
        assert field.unit == "length"
        assert set(field.families) == {"shell", "solid", "beam"}
        for _kind, (eids, values) in field.families.items():
            assert len(eids) == len(values)
            np.testing.assert_allclose(values, 5.0)
        np.testing.assert_array_equal(field.families["shell"][0], SHELL_IDS)
        # the same run is no distance at all
        same = d3plot_run_distance(a, 0, a)
        assert all(np.all(v == 0) for _e, v in same.families.values())
        # the other run's state can be named: a's state 1 against b's state 0
        explicit = d3plot_run_distance(a, 1, b, 0)
        assert explicit.families["solid"][1][0] > 5.0     # states 1000 apart in x, y, z


def test_run_distance_leaves_out_deleted_and_missing_elements(tmp_path) -> None:
    from HBMToolbox.Tools import d3plot_run_distance

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _write_shifted_run(tmp_path / "a" / "d3plot", (0, 0, 0), deletion=True, gone=(2,))
    _write_shifted_run(tmp_path / "b" / "d3plot", (0, 0, 2.0), deletion=True)
    with D3plot(str(tmp_path / "a" / "d3plot")) as a, D3plot(str(tmp_path / "b" / "d3plot")) as b:
        last = d3plot_run_distance(a, N_STATES - 1, b)
        eids, values = last.families["shell"]
        np.testing.assert_array_equal(eids, SHELL_IDS)
        assert values[0] == pytest.approx(2.0)
        assert np.isnan(values[1])                  # shell 3002 is deleted in a
    # an element the other run lacks is not in the result (a fresh pair: how
    # two runs line up is worked out once per pair, the meshes never change)
    with D3plot(str(tmp_path / "a" / "d3plot")) as a, D3plot(str(tmp_path / "b" / "d3plot")) as b:
        b.element_shell_ids = np.array([3001, 9999])
        assert list(d3plot_run_distance(a, 0, b).families["shell"][0]) == [3001]


def test_run_distance_needs_positions(tmp_path) -> None:
    from HBMToolbox.Tools import d3plot_run_distance

    _write_d3plot(tmp_path / "d3plot")
    with D3plot(str(tmp_path / "d3plot")) as a:
        class NoDisp:
            header = type("H", (), {"has_disp": False})()
            n_states = 1
        with pytest.raises(ValueError, match="no nodal displacement"):
            d3plot_run_distance(a, 0, NoDisp())
