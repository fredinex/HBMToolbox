"""tune_malloc: glibc's allocator set up for a process that holds models."""

from __future__ import annotations

import sys

import pytest
from HBMToolbox.malloc import trim, tune_malloc


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_it_takes_effect_on_glibc_and_can_be_called_twice():
    assert tune_malloc() is True
    assert tune_malloc() is True


def test_off_linux_it_does_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert tune_malloc() is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_trim_runs_on_glibc():
    assert trim() is True


def test_off_linux_trim_does_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert trim() is False
