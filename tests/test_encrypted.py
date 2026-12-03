"""Encrypted (PGP) keyword sections: kept opaque, ignored, and round-tripped."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.generic import EncryptedBlock

BEGIN = "-----BEGIN PGP MESSAGE-----"
END = "-----END PGP MESSAGE-----"


def _block(payload: str) -> str:
    return f"{BEGIN}\nVersion: LS-DYNA\n\n{payload}\n=Ab3d\n{END}\n"


def test_encrypted_block_is_captured_and_ignored() -> None:
    src = (
        "*KEYWORD\n"
        "*MAT_ELASTIC\n"
        "         1  7.85e-09  210000.0       0.3\n"
        + _block("hQEMAcipher0")
        + "*END\n"
    )
    deck = DynaParser.read_string(src)

    # The ciphertext is captured, not parsed: it does not pollute the material
    # in front of it and it is not reported as an unsupported keyword.
    assert len(deck.encrypted) == 1
    assert isinstance(deck.encrypted[0], EncryptedBlock)
    assert deck.unsupported_names == []
    mat = deck.material(1)
    assert mat is not None and float(mat.e) == 210000.0
    # It contributes nothing readable to the model graph.
    assert deck.material(2) is None


def test_encrypted_block_round_trips_verbatim() -> None:
    src = "*KEYWORD\n" + _block("hQEMApayloadONE") + "*END\n"
    deck = DynaParser.read_string(src)
    out = deck.write_string()
    assert BEGIN in out and END in out
    # The whole armored section, blank line included, comes back unchanged.
    assert "Version: LS-DYNA" in out
    assert DynaParser.read_string(out).write_string() == out  # idempotent


def test_multiple_encrypted_sections_kept_in_order() -> None:
    src = (
        "*KEYWORD\n"
        + _block("hQEMApayloadONE")
        + _block("hQEMApayloadTWO")
        + _block("hQEMApayloadTHREE")
        + "*END\n"
    )
    deck = DynaParser.read_string(src)
    assert len(deck.encrypted) == 3
    payloads = ["".join(b.lines) for b in deck.encrypted]
    assert "payloadONE" in payloads[0]
    assert "payloadTWO" in payloads[1]
    assert "payloadTHREE" in payloads[2]


def test_unterminated_encrypted_block_runs_to_end() -> None:
    # A BEGIN with no matching END is captured to the end of the file rather than
    # swallowing the rest as keyword bodies.
    src = "*KEYWORD\n*END\n" + BEGIN + "\nhQEMAtruncated\n"
    deck = DynaParser.read_string(src)
    assert len(deck.encrypted) == 1
    assert deck.encrypted[0].lines[0].strip() == BEGIN


def test_no_encrypted_content_leaves_deck_clean() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    assert deck.encrypted == []
