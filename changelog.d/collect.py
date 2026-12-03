"""Move the fragments under changelog.d/ into CHANGELOG.md, then delete them.

Each fragment ``changelog.d/<Section>/<stamp>-<slug>.md`` goes to the top of the
``### <Section>`` heading under ``## [Unreleased]`` (made if missing), newest
stamp first. Run through ``./build.sh --changelog``; see README.md here.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHANGELOG = HERE.parent / "CHANGELOG.md"
UNRELEASED = "## [Unreleased]"


def fragments() -> dict[str, list[Path]]:
    """Section name -> its fragment files, newest first."""
    found: dict[str, list[Path]] = {}
    dirs = (p for p in HERE.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    for section in sorted(dirs):
        files = sorted(section.glob("*.md"), reverse=True)
        if files:
            found[section.name] = files
    return found


def collect() -> int:
    found = fragments()
    if not found:
        print("no changelog fragments")
        return 0
    lines = CHANGELOG.read_text(encoding="utf-8").splitlines()
    try:
        top = lines.index(UNRELEASED)
    except ValueError:
        sys.exit(f"{CHANGELOG.name}: no '{UNRELEASED}' heading")
    end = next((i for i in range(top + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    # Reversed, so the new sections -- each put first under [Unreleased] --
    # end up in name order.
    for section, files in reversed(found.items()):
        body: list[str] = []
        for f in files:
            body += f.read_text(encoding="utf-8").strip("\n").splitlines()
        heading = f"### {section}"
        at = next((i for i in range(top + 1, end) if lines[i] == heading), None)
        if at is None:                       # a new section, first under [Unreleased]
            new = ["", heading, "", *body]
            lines[top + 1:top + 1] = new
        else:                                # above the section's first entry
            at += 2 if at + 1 < end and lines[at + 1] == "" else 1
            new = body
            lines[at:at] = new
        end += len(new)
        print(f"{section}: {len(files)} fragment(s)")
    CHANGELOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for files in found.values():
        for f in files:
            f.unlink()
    for section in found:
        if not any((HERE / section).iterdir()):
            (HERE / section).rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(collect())
