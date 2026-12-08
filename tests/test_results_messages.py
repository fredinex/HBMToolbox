"""HBMToolbox.Results.messages: a run's d3hsp / messag / mes* files.

The files here are written by hand in the form LS-DYNA prints; no real run is
in the repository.
"""

from __future__ import annotations

import pytest
from HBMToolbox.Results.messages import read_messages
from HBMToolbox.Results.run import discover

PROGRESS = """\
 *** termination time reached ***
     1000 t 9.9990E+00 dt 1.00E-02 write d3plot file            12/08/26 10:00:00
"""

NORMAL_END = """\
 N o r m a l    t e r m i n a t i o n                          12/08/26 10:00:01

 Problem time       =    1.0000E+01
 Problem cycle      =      1001
 Elapsed time      42 seconds for    1001 cycles using  4 MPP procs
"""

INPUT_ERROR = """\
 *** Error 10144 (KEY+144)
     node set for imposed boundary # 99 is not found.
 *** Error 10133 (KEY+133)
 *** Error 10144 (KEY+144)

     node set for imposed boundary # 99 is not found.
     (This is #1 in the input order)

 *** Warning 10383 (KEY+383)
     skipping nonexistent *LOAD_NODE_SET setid 99

 *** Error 10133 (KEY+133)
     keyword input phase failed with: 2 errors

 E r r o r   t e r m i n a t i o n                             10/29/26 20:57:07

 Problem time       =    0.0000E+00
 Problem cycle      =         0
"""


def write(directory, name, text):
    path = directory / name
    path.write_text(text, encoding="latin-1")
    return path


def test_a_normal_run_reads_as_ok(tmp_path):
    write(tmp_path, "messag", PROGRESS + NORMAL_END)
    msgs = read_messages(tmp_path)
    assert msgs.ok
    assert msgs.termination == "normal"
    assert msgs.terminated_at == "12/08/26 10:00:01"
    assert msgs.time_reached
    assert msgs.end_time == pytest.approx(10.0)
    assert msgs.problem_cycle == 1001
    assert msgs.elapsed == 42.0
    assert "normal termination 12/08/26 10:00:01 at t=10, cycle 1001 -- OK" in msgs.summary()


def test_an_input_error_is_grouped_by_number_with_its_text(tmp_path):
    write(tmp_path, "d3hsp", INPUT_ERROR)
    msgs = read_messages(tmp_path / "d3hsp")
    assert msgs.termination == "error"
    assert not msgs.ok
    errors = {m.number: m for m in msgs.errors}
    assert set(errors) == {10133, 10144}
    assert errors[10144].count == 2
    assert errors[10144].code == "KEY+144"
    assert errors[10144].texts == (
        "node set for imposed boundary # 99 is not found.",
        "node set for imposed boundary # 99 is not found. (This is #1 in the input order)")
    assert errors[10133].text == "keyword input phase failed with: 2 errors"
    assert errors[10144].where == "d3hsp:1"
    (warning,) = msgs.warnings
    assert warning.number == 10383 and warning.text.startswith("skipping nonexistent")
    assert msgs.end_time == 0.0
    assert "errors (4):" in msgs.summary()


def test_d3hsp_repeating_messag_is_not_counted_twice(tmp_path):
    write(tmp_path, "d3hsp", INPUT_ERROR)
    write(tmp_path, "messag", INPUT_ERROR)
    msgs = read_messages(tmp_path)
    assert [f.name for f in msgs.files] == ["d3hsp", "messag"]
    assert {m.number: m.count for m in msgs.errors} == {10133: 2, 10144: 2}


def test_an_mpp_run_reads_every_mes_file_as_one_family(tmp_path):
    """One mes file per process: counts add up, one error ending ends the run."""
    neg = (" *** Error 40509 (STR+509)\n"
           "     negative volume in solid element # 474 cycle 5857 time 1.9296E-01\n\n")
    write(tmp_path, "mes0000", " *** Warning 20001 (STR+1)\n     first\n\n" + PROGRESS)
    write(tmp_path, "mes0001", " *** Warning 20001 (STR+1)\n     second\n\n")
    write(tmp_path, "mes0002", neg + " E r r o r   t e r m i n a t i o n   12/08/26 10:00:02\n")
    write(tmp_path, "mes0003", neg)   # the same element, told by another process
    write(tmp_path, "d3hsp", " *** Warning 20001 (STR+1)\n     first\n\n")
    files = discover(tmp_path)
    assert [f.name for f in files.mes] == ["mes0000", "mes0001", "mes0002", "mes0003"]

    msgs = read_messages(files)
    assert msgs.termination == "error"
    assert msgs.terminated_at == "12/08/26 10:00:02"
    (warning,) = msgs.warnings
    assert warning.count == 2            # mes0000 + mes0001; d3hsp's one is the same
    assert warning.texts == ("first", "second")
    (volume,) = msgs.negative_volumes
    assert (volume.element, volume.kind, volume.cycle) == (474, "solid", 5857)
    assert volume.time == pytest.approx(0.19296)
    assert volume.where == "mes0002:2"
    assert msgs.last_cycle == (1000, pytest.approx(9.999))


def test_a_killed_run_has_no_termination_and_ends_at_its_last_cycle(tmp_path):
    write(tmp_path, "messag", PROGRESS)
    msgs = read_messages(tmp_path)
    assert msgs.termination is None
    assert not msgs.ok
    assert msgs.end_time == pytest.approx(9.999)
    assert msgs.ending().startswith("no termination line")


def test_what_does_not_parse_is_reported_not_guessed(tmp_path):
    write(tmp_path, "messag", " *** Error in something unforeseen\n"
                              " warning: negative volume somewhere\n"
                              " NaN detected on processor # 3\n" + NORMAL_END)
    msgs = read_messages(tmp_path)
    assert msgs.n_unrecognised == 2
    assert msgs.unrecognised[0] == "messag:1: *** Error in something unforeseen"
    assert msgs.nan == 1
    assert not msgs.ok
    assert "not recognised (2 lines):" in msgs.summary()


def test_a_run_without_message_files_says_so(tmp_path):
    write(tmp_path, "model.k", "*KEYWORD\n*END\n")
    msgs = read_messages(tmp_path)
    assert msgs.files == ()
    assert not msgs.ok
    assert msgs.ending() == "no message files"


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_messages([tmp_path / "messag"])


def test_a_message_without_a_blank_line_after_it_does_not_swallow_what_follows(tmp_path):
    write(tmp_path, "mes0000", " *** Warning 40000 (STR+0)\n"
                               "     contact 3 is slow\n"
                               "     2000 t 2.0000E+00 dt 1.00E-03 write d3plot file\n"
                               "     NaN detected on processor # 0\n"
                               "     500 t 5.0000E-01 dt 1.00E-03 flush i/o buffers\n")
    msgs = read_messages(tmp_path)
    assert msgs.warnings[0].texts == ("contact 3 is slow",)
    assert msgs.nan == 1
    assert msgs.last_cycle == (2000, pytest.approx(2.0))   # the furthest, not the last read


OUT_OF_RANGE = """\
 *** termination due to out-of-range forces

 number of nodes has out-of-range forces     5
      101      102      103
      104
      105    1.0E+21   -3.0E+20    0.0

 E r r o r   t e r m i n a t i o n                             12/08/26 11:00:00
"""


def test_out_of_range_forces_name_their_nodes(tmp_path):
    write(tmp_path, "messag", OUT_OF_RANGE)
    msgs = read_messages(tmp_path)
    (oor,) = msgs.out_of_range
    assert oor.kind == "forces"
    assert oor.nodes == (101, 102, 103, 104, 105)
    assert oor.stated == 5
    assert oor.where == "messag:1"
    assert msgs.termination == "error"          # the list does not swallow it
    assert msgs.n_unrecognised == 0
    assert not msgs.ok
    assert "out-of-range forces: 5 node(s): 101, 102, 103, 104, 105" in msgs.summary()


def test_out_of_range_nodes_of_every_process_together(tmp_path):
    write(tmp_path, "mes0000", " out-of-range velocities\n   node   7\n   node   8\n\n")
    write(tmp_path, "mes0001", " out-of-range velocities\n   node   9\n\n")
    (oor,) = read_messages(tmp_path).out_of_range
    assert (oor.kind, oor.nodes) == ("velocities", (7, 8, 9))


def test_a_stated_count_the_ids_do_not_reach_is_reported(tmp_path):
    write(tmp_path, "messag", " *** termination due to out-of-range forces\n"
                              " number of nodes has out-of-range forces   3\n"
                              "   12   13\n\n")
    msgs = read_messages(tmp_path)
    assert msgs.out_of_range[0].nodes == (12, 13)
    assert msgs.unrecognised == ("messag:1: out-of-range forces: 3 nodes stated, 2 ids read",)


def test_a_mere_mention_of_out_of_range_is_not_a_finding(tmp_path):
    write(tmp_path, "d3hsp", "   check for out-of-range forces ......... 1\n"
                             "   some other echo line\n" + NORMAL_END)
    msgs = read_messages(tmp_path)
    assert msgs.out_of_range == ()
    assert msgs.ok


MENTIONING = """\
 *** Warning 40509 (SOL+509)
     shell element # 77 has a large aspect ratio

 *** Warning 40509 (SOL+509)
     shell element # 78 has a large aspect ratio

 *** Warning 40509 (SOL+509)
     shell element # 79 has a large aspect ratio

 *** Warning 40509 (SOL+509)
     shell element # 80 has a large aspect ratio

 *** Warning 21245 (SOL+1245)
     node 4711 of part ID 12 is not attached; element 5 too.
     number of nodes 364 is a count.

 *** Warning 10383 (KEY+383)
     node set for imposed boundary # 99 is not found.

 N o r m a l    t e r m i n a t i o n                          12/08/26 10:00:01
"""


def test_a_message_names_its_nodes_elements_and_parts_every_time_it_was_written(tmp_path):
    """Every occurrence's ids are kept -- the examples keep only three texts --
    with the element's family where the text says it; a node set and a count
    are no node."""
    write(tmp_path, "messag", MENTIONING)
    warnings = {m.number: m for m in read_messages(tmp_path / "messag").warnings}
    aspect = warnings[40509]
    assert len(aspect.texts) == 3 and aspect.count == 4
    assert aspect.mentions == tuple(("element:shell", e) for e in (77, 78, 79, 80))
    assert warnings[21245].mentions == (("node", 4711), ("part", 12), ("element", 5))
    assert warnings[10383].mentions == ()


@pytest.mark.parametrize("text, found", [
    ("solid element 9 inverted", [("element:solid", 9)]),
    ("brick element number 3", [("element:solid", 3)]),
    ("discrete element id = 41", [("element:beam", 41)]),
    ("thick shell element 6", [("element:tshell", 6)]),
    ("nodes 1 and 2", [("node", 1)]),
    ("Part 7 has no mass", [("part", 7)]),
    ("number of nodes 364", []),
])
def test_mentions_reads_the_ways_a_text_names_an_entity(text, found):
    from HBMToolbox.Results.messages import mentions

    assert mentions(text) == found
