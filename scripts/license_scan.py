#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""License scan over the resolved dependency tree.

Checks the shipped dependency tree, the default install **and each optional extra** (`ui`,
`langfuse`, `bedrock`, …), and fails on:

* any copyleft (GPL/LGPL/AGPL) node;
* any weak-copyleft (MPL, EPL, CDDL) node that is not in the reviewed list below;
* any node whose license metadata is missing or ``UNKNOWN`` and that is not in the reviewed list.

Reviewed nodes are pinned to the license string they were reviewed under, so a release that
changes its license needs review again. Reviewed weak-copyleft nodes are printed on every run. The
scanner is `pip-licenses` (MIT); this script drives it per extra and classifies the results.

The classification is a pure function (:func:`classify`) so it is unit-testable on a fixture
manifest without resolving a real environment; :func:`scan` wires it to a live `uv`-resolved env
per extra. `just license-scan` calls :func:`main`.

Usage:
    uv run python scripts/license_scan.py            # scan default + every extra, exit non-zero
    on copyleft
    uv run python scripts/license_scan.py --extra bedrock   # scan one extra
    uv run python scripts/license_scan.py --list-scopes     # print the scopes a full scan covers
    uv run python scripts/license_scan.py --manifest ui=licenses.json   # classify a saved
    pip-licenses JSON for a scope instead of resolving it (repeatable)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYPROJECT = _REPO_ROOT / "pyproject.toml"

# Copyleft license families forbidden in the shipped tree. Matched case-insensitively as
# substrings of the reported license string, with permissive carve-outs handled below.
_COPYLEFT_MARKERS = ("gpl", "lgpl", "agpl", "gnu general public", "gnu lesser", "gnu affero")

# Permissive licenses whose SPDX text contains a forbidden substring by coincidence. "LGPLLREF"
# never occurs; the real trap is a dual-license string like "MPL-2.0 OR LGPL-2.1" — we treat any
# node whose license names a copyleft family as an offender (conservative — flag for review).
_PERMISSIVE_EXCEPTIONS: frozenset[str] = frozenset()

# Word-bounded so a full license text ("... IMPLIED ...") does not read as MPL.
_WEAK_COPYLEFT = re.compile(
    r"\bmpl\b|mozilla public|\bepl\b|eclipse public|\bcddl\b|common development and distribution",
    re.IGNORECASE,
)

# Weak-copyleft nodes reviewed for the shipped tree, with the license names they were reviewed
# under. Each is used as an unmodified dependency; MPL-2.0 obligations apply only to modified
# files of the covered package. A package's license string can list several names (its License
# field and its classifiers, joined by "; " in either order); it passes only when every name in it
# is one reviewed here, so a new name still needs review.
REVIEWED_WEAK_COPYLEFT: dict[str, tuple[tuple[str, ...], str]] = {
    "certifi": (
        # certifi 2026.10.23 declares the SPDX "MPL-2.0" License field beside its classifier.
        ("Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"),
        "Mozilla's CA bundle, required by httpx and requests; used unmodified",
    ),
    "tqdm": (
        ("MPL-2.0 AND MIT",),
        "progress bars, required by huggingface-hub and datasets; unmodified",
    ),
}

# Packages whose own license is permissive but whose license text also covers copyleft libraries
# bundled in their wheels, reviewed per bundled component. The text lists each bundled library in
# a section that starts with a "Name:" line and has a "License:" line. A package passes only when
# its own text, before the first such section, names no copyleft family, and every section that
# does names one of the licenses reviewed here; any other copyleft text fails as before. This is an
# exception to the no-copyleft rule, made for libraries the package ships unmodified as separate
# shared libraries.
REVIEWED_BUNDLED_COPYLEFT: dict[str, tuple[frozenset[str], str]] = {
    "scipy": (
        frozenset({"GPL-3.0-or-later WITH GCC-exception-3.1", "LGPL-2.1-or-later"}),
        "the GCC runtime (libgfortran, libgcc) under the GCC Runtime Library Exception, which "
        "allows its use from non-GPL software, and libquadmath under LGPL-2.1-or-later, both "
        "bundled unmodified in scipy's wheels as shared libraries",
    ),
}

_BUNDLED_SECTION = re.compile(r"^[ \t]*Name:[ \t]*(?P<name>.+?)[ \t]*$", re.MULTILINE)
_BUNDLED_LICENSE = re.compile(r"^[ \t]*License:[ \t]*(?P<license>.+?)[ \t]*$", re.MULTILINE)


def _names_copyleft(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _COPYLEFT_MARKERS)


def _is_reviewed_bundled(name: str, license_str: str) -> bool:
    """Whether ``license_str`` names a copyleft family only in reviewed bundled sections."""
    entry = REVIEWED_BUNDLED_COPYLEFT.get(name)
    if entry is None:
        return False
    starts = [match.start() for match in _BUNDLED_SECTION.finditer(license_str)]
    if not starts or _names_copyleft(license_str[: starts[0]]):
        return False
    for begin, end in zip(starts, [*starts[1:], len(license_str)], strict=True):
        section = license_str[begin:end]
        if not _names_copyleft(section):
            continue
        declared = _BUNDLED_LICENSE.search(section)
        if declared is None or declared.group("license") not in entry[0]:
            return False
    return True


# Nodes whose wheel declares no license metadata, with the license read from the LICENSE file the
# wheel ships, at the version named.
REVIEWED_UNKNOWN: dict[str, tuple[str, str]] = {
    "agent-client-protocol": ("UNKNOWN", "Apache-2.0 per its bundled LICENSE (checked at 0.12.1)"),
    "autoevals": ("UNKNOWN", "MIT per its bundled LICENSE (checked at 0.3.0)"),
    "polyleven": ("UNKNOWN", "MIT per its bundled LICENSE (checked at 0.11.0)"),
}


@dataclass
class Findings:
    """One scope's classification: what fails the scan, and the reviewed nodes it reports."""

    copyleft: list[tuple[str, str]] = field(default_factory=list)
    weak_copyleft: list[tuple[str, str]] = field(default_factory=list)
    unknown: list[tuple[str, str]] = field(default_factory=list)
    reviewed_weak_copyleft: list[tuple[str, str]] = field(default_factory=list)
    reviewed_bundled_copyleft: list[tuple[str, str]] = field(default_factory=list)

    @property
    def failures(self) -> int:
        return len(self.copyleft) + len(self.weak_copyleft) + len(self.unknown)


def _is_reviewed(reviewed: dict[str, tuple[str, str]], name: str, license_str: str) -> bool:
    entry = reviewed.get(name)
    return entry is not None and entry[0] == license_str


def _is_reviewed_weak(name: str, license_str: str) -> bool:
    """Whether every license name ``license_str`` lists is one ``name`` was reviewed under."""
    entry = REVIEWED_WEAK_COPYLEFT.get(name)
    names = {part.strip() for part in license_str.split(";") if part.strip()}
    return entry is not None and bool(names) and names <= set(entry[0])


def classify(packages: Iterable[dict[str, str]]) -> Findings:
    """Classify pip-licenses-shaped records (``{"Name", "License"}``) for one scope."""
    packages = list(packages)
    findings = Findings()
    copyleft = {name for name, _ in copyleft_offenders(packages)}
    for pkg in packages:
        name = pkg.get("Name", "?")
        license_str = (pkg.get("License", "") or "").strip()
        entry = (name, license_str)
        if name in copyleft:
            if _is_reviewed_bundled(name, license_str):
                findings.reviewed_bundled_copyleft.append(entry)
            else:
                findings.copyleft.append(entry)
        elif license_str.upper() in ("", "UNKNOWN"):
            if not _is_reviewed(REVIEWED_UNKNOWN, name, license_str or "UNKNOWN"):
                findings.unknown.append(entry)
        elif _WEAK_COPYLEFT.search(license_str):
            if _is_reviewed_weak(name, license_str):
                findings.reviewed_weak_copyleft.append(entry)
            else:
                findings.weak_copyleft.append(entry)
    return findings


def copyleft_offenders(packages: Iterable[dict[str, str]]) -> list[tuple[str, str]]:
    """Return ``(name, license)`` for every package whose license names a copyleft family.

    Pure classification over pip-licenses-shaped records (``{"Name", "License"}``) — the unit-
    testable core. Conservative: any copyleft substring flags the node for review, because no
    copyleft node may ship.
    """
    offenders: list[tuple[str, str]] = []
    for pkg in packages:
        name = pkg.get("Name", "?")
        license_str = (pkg.get("License", "") or "").lower()
        if name in _PERMISSIVE_EXCEPTIONS:
            continue
        if any(marker in license_str for marker in _COPYLEFT_MARKERS):
            offenders.append((name, pkg.get("License", "")))
    return offenders


def _all_extras() -> list[str]:
    """Every optional extra declared in pyproject (the scan iterates each one)."""
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return sorted(data.get("project", {}).get("optional-dependencies", {}).keys())


def _resolve_and_list(extra: str | None) -> list[dict[str, str]]:
    """Resolve the env for the default install (extra=None) or one extra, and pip-licenses it.

    Uses ``uv run --no-project --isolated`` from a temporary directory, with the package + extra
    installed into an ephemeral env so the resolved tree matches what a user would get, then runs
    ``pip-licenses --format=json`` (which leaves out pip-licenses and its own dependencies).
    """
    target = f"{_REPO_ROOT}[{extra}]" if extra else str(_REPO_ROOT)
    cmd = [
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--with",
        "pip-licenses",
        "--with",
        target,
        "pip-licenses",
        "--format=json",
    ]
    # Run outside the checkout: inside it, uv picks the project's .venv as the base interpreter and
    # layers the --with packages over it, so every scope would list the whole dev environment.
    with tempfile.TemporaryDirectory(prefix="license-scan-") as cwd:
        result = subprocess.run(  # noqa: S603
            cmd, cwd=cwd, capture_output=True, text=True, check=True
        )
    return json.loads(result.stdout)


def scan(extras: list[str] | None = None) -> dict[str, Findings]:
    """Scan the default tree + each extra; return ``{scope: findings}``."""
    scopes: list[str | None] = [None, *(extras if extras is not None else _all_extras())]
    return {extra or "(default)": classify(_resolve_and_list(extra)) for extra in scopes}


def _scan_manifests(manifests: list[str]) -> dict[str, Findings]:
    """Classify saved pip-licenses JSON files given as ``SCOPE=FILE``, without resolving."""
    findings: dict[str, Findings] = {}
    for spec in manifests:
        scope, sep, path = spec.partition("=")
        if not sep or not scope or not path:
            raise SystemExit(f"--manifest takes SCOPE=FILE, got {spec!r}")
        try:
            packages = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read the manifest for {scope!r} at {path}: {exc}") from exc
        findings[scope] = classify(packages)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dependency license scan.")
    parser.add_argument("--extra", default=None, help="scan only this extra (default: all + base)")
    parser.add_argument(
        "--manifest",
        action="append",
        default=None,
        metavar="SCOPE=FILE",
        help="classify a saved pip-licenses JSON for SCOPE instead of resolving (repeatable)",
    )
    parser.add_argument(
        "--list-scopes", action="store_true", help="print the scopes a full scan covers and exit"
    )
    args = parser.parse_args(argv)

    if args.list_scopes:
        print("\n".join(["(default)", *_all_extras()]))
        return 0
    if args.manifest:
        findings = _scan_manifests(args.manifest)
    else:
        findings = scan([args.extra] if args.extra else None)

    for scope, found in findings.items():
        for name, lic in found.reviewed_weak_copyleft:
            reason = REVIEWED_WEAK_COPYLEFT[name][1]
            print(f"note: reviewed weak copyleft in {scope}: {name} ({lic}): {reason}")
        for name, _lic in found.reviewed_bundled_copyleft:
            reason = REVIEWED_BUNDLED_COPYLEFT[name][1]
            print(f"note: reviewed bundled copyleft in {scope}: {name}: {reason}")
        for name, lic in found.copyleft:
            print(f"COPYLEFT in {scope}: {name} ({lic})", file=sys.stderr)
        for name, lic in found.weak_copyleft:
            print(f"WEAK COPYLEFT in {scope}: {name} ({lic}): not reviewed", file=sys.stderr)
        for name, lic in found.unknown:
            print(f"UNKNOWN LICENSE in {scope}: {name} ({lic or 'none declared'})", file=sys.stderr)

    copyleft = sum(len(f.copyleft) for f in findings.values())
    failures = sum(f.failures for f in findings.values())
    if failures:
        print(
            f"license-scan FAILED: {copyleft} copyleft node(s) in the shipped tree (GPL, LGPL and "
            f"AGPL are not allowed) and {failures - copyleft} weak-copyleft or unknown-license "
            "node(s) that need review; add a reviewed node to REVIEWED_WEAK_COPYLEFT or "
            "REVIEWED_UNKNOWN in scripts/license_scan.py with its license and reason.",
            file=sys.stderr,
        )
        return 1
    print(
        "license-scan OK: no unreviewed copyleft, weak-copyleft or unknown-license node, "
        f"in {_scanned(list(findings))}."
    )
    return 0


def _scanned(scopes: list[str]) -> str:
    """The scopes a run scanned, in words: "the default install and the ui and synth extras"."""
    default = [s for s in scopes if s in ("(default)", "default")]
    extras = [s for s in scopes if s not in default]
    parts = ["the default install"] if default else []
    if len(extras) == 1:
        parts.append(f"the {extras[0]} extra")
    elif extras:
        parts.append(f"the {', '.join(extras[:-1])} and {extras[-1]} extras")
    return " and ".join(parts) or "no scope"


if __name__ == "__main__":
    raise SystemExit(main())
