"""The Tools' shared check-report contract (HBMToolbox.Tools.report).

`ok` answers "did I find anything"; `complete` answers "did I look at everything".
Only both together mean clean -- the distinction the checks kept losing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from HBMToolbox.Tools import CheckReport, Skip


@dataclass
class _Report(CheckReport):
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings


def test_a_report_that_found_nothing_is_not_complete_if_it_skipped_something() -> None:
    rep = _Report()
    assert rep.ok and rep.complete                    # nothing found, nothing missed
    rep.skip("shell element 2", "undefined node")
    assert rep.ok                                     # still found nothing ...
    assert not rep.complete                           # ... but did not look at it all


def test_skip_records_what_and_why() -> None:
    rep = _Report()
    rep.skip("contact 'x'", "no facets on a side")
    assert rep.skipped == [Skip("contact 'x'", "no facets on a side")]
    assert str(rep.skipped[0]) == "contact 'x': no facets on a side"


def test_coverage_groups_by_reason() -> None:
    rep = _Report()
    assert rep.coverage() == ""                       # nothing to say when complete
    for eid in (2, 7):
        rep.skip(f"shell element {eid}", "undefined node")
    assert rep.coverage() == "2 skipped: undefined node"
    rep.skip("contact 'c'", "a side could not be resolved")
    assert rep.coverage() == ("3 skipped: 1 a side could not be resolved, "
                              "2 undefined node")


def test_subclass_keeps_its_own_positional_field_order() -> None:
    # `skipped` is keyword-only on the base, so a subclass's first field stays first
    rep = _Report(["a finding"])
    assert rep.findings == ["a finding"] and not rep.ok and rep.complete
