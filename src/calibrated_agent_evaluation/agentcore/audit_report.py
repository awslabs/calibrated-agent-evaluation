# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lines ``audit`` prints: an A/B test's vendor claim, and an arms read's traffic.

Vendor-free; reads records only. AgentCore's figures are printed under a vendor-claim heading as
returned: they feed no Calibrated Agent Evaluation verdict. Each command's block marks which lines
plain output prints (the claim's state and what qualifies it, what the read found) and which only
``--explain`` adds, so explain mode prints every line once.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from calibrated_agent_evaluation.agentcore.audit_types import (
    AbTestClaimRecord,
    ArmAssignment,
    AuditRecord,
    BundleVersionRef,
    RecommendationClaimRecord,
)

if TYPE_CHECKING:
    from calibrated_agent_evaluation.improve.report import ImproveRecord

__all__ = [
    "VENDOR_CLAIM_HEADING",
    "AuditLines",
    "ReadSummary",
    "arms_output",
    "assigned_any",
    "bundle_differences",
    "claim_lines",
    "claim_output",
    "read_summary",
    "recommendation_lines",
    "recommendation_output",
    "render_report",
]

VENDOR_CLAIM_HEADING = "AgentCore reported (vendor claim, not evidence)"


@dataclass
class AuditLines:
    """A command's lines in print order, each marked as plain or shown only under ``--explain``."""

    entries: list[tuple[str, bool]] = field(default_factory=list)

    def add(self, line: str, *, plain: bool = False) -> None:
        """Append ``line``; a ``plain`` line is printed without ``--explain`` too."""
        self.entries.append((line, plain))

    @property
    def lines(self) -> list[str]:
        """Every line, in print order."""
        return [line for line, _ in self.entries]

    @property
    def plain(self) -> list[str]:
        """The lines plain output prints."""
        return [line for line, plain in self.entries if plain]

    @property
    def explained(self) -> list[str]:
        """The lines ``--explain`` adds to the plain ones."""
        return [line for line, plain in self.entries if not plain]


def bundle_differences(control: BundleVersionRef, treatment: BundleVersionRef) -> list[str]:
    """Each component, and each top-level key of a component, whose digest differs between two."""
    before = {c.component_id: c for c in control.components}
    after = {c.component_id: c for c in treatment.components}
    out: list[str] = []
    for cid in sorted(set(before) | set(after)):
        a, b = before.get(cid), after.get(cid)
        if a is None or b is None:
            out.append(f"component {cid} is only in {'T1' if a is None else 'C'}")
            continue
        if a.sha256 == b.sha256:
            continue
        keys_a = {k.key: k.sha256 for k in a.keys}
        keys_b = {k.key: k.sha256 for k in b.keys}
        changed = sorted(k for k in set(keys_a) | set(keys_b) if keys_a.get(k) != keys_b.get(k))
        out.append(f"component {cid}" + (f": key {', '.join(changed)}" if changed else ""))
    return out


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g}"


def claim_lines(record: AbTestClaimRecord) -> list[str]:
    """The vendor-claim block for one A/B test read, every line."""
    return claim_output(record).lines


def claim_output(record: AbTestClaimRecord) -> AuditLines:
    """The vendor-claim block for one A/B test read.

    Plain output prints the heading, the test's state and read time, and what qualifies the
    claim: that it is provisional (with the analysis time), that the arms are an A/A comparison,
    or that AgentCore reported no results. The arms and the figures are explained lines.
    """
    out = AuditLines()
    out.add(VENDOR_CLAIM_HEADING, plain=True)
    out.add(
        f"  A/B test {record.ab_test_id} ({record.name}): status {record.status}, execution "
        f"{record.execution_status}",
        plain=True,
    )
    out.add(f"  read at {record.read_at}; claim record {record.record_id}", plain=True)
    if record.provisional:
        out.add(
            f"  provisional: the test is {record.execution_status}; analysis time "
            f"{record.analysis_timestamp or 'none yet'}",
            plain=True,
        )
    for variant in record.variants:
        if variant.bundle is not None:
            what = f"bundle {variant.bundle.bundle_arn} version {variant.bundle.version_id}"
        else:
            what = f"gateway target {variant.target_name}"
        out.add(f"  arm {variant.name} (weight {variant.weight}): {what}")
    bundles = [v.bundle for v in record.variants if v.bundle is not None]
    if record.identical_arms:
        out.add(
            "  A/A comparison: both arms' bundle versions have identical components", plain=True
        )
    elif len(bundles) == 2:
        for diff in bundle_differences(bundles[0], bundles[1]):
            out.add(f"  differs between the arms: {diff}")
    if not record.evaluator_claims:
        out.add(
            f"  AgentCore reported no results (status {record.status}, execution "
            f"{record.execution_status})",
            plain=True,
        )
    else:
        out.add(
            f"  {len(record.evaluator_claims)} evaluator comparison(s) by an undocumented test, "
            "with no documented correction across them"
        )
    for claim in record.evaluator_claims:
        out.add(f"  evaluator {claim.evaluator_arn}")
        c = claim.control
        out.add(
            f"    {c.variant_name}: mean {_fmt(c.mean)}, sample size {c.sample_size} "
            "(the number of sessions evaluated)"
        )
        for v in claim.variants:
            out.add(
                f"    {v.variant_name}: mean {_fmt(v.mean)}, sample size {v.sample_size}; change "
                f"{_fmt(v.absolute_change)} ({_fmt(v.percent_change)}%), interval "
                f"[{_fmt(v.ci_lower)}, {_fmt(v.ci_upper)}] (level not stated by AgentCore), "
                f"p {_fmt(v.p_value)}, significant {v.is_significant}"
            )
    if record.error_details:
        out.add(f"  error details: {'; '.join(record.error_details)}")
    return out


def arms_output(
    *,
    read_id: str,
    counts: Mapping[str, int],
    stored: int,
    omni: bool,
    rekey_sessions: bool,
    missing_from_store: Sequence[str] | None = None,
    arns_seen: Iterable[str] = (),
    store: str = "this root's trace store",
) -> AuditLines:
    """The summary of one arms read.

    ``missing_from_store`` is the assigned trace ids ``store`` does not hold, or ``None`` when the
    store was not checked. Plain output prints the counts per arm, that no trace was assigned when
    none was, and the missing-from-store count; the breakdowns are explained lines.
    """
    path = "Omni" if omni else "Logs Insights"
    assigned = (
        f"{counts.get('C.traces', 0)} trace(s) assigned to C and {counts.get('T1.traces', 0)} to "
        f"T1, {counts.get('refused', 0)} refused"
    )
    kept = f"{stored} assignment(s) stored" if stored else "unchanged, nothing stored"
    out = AuditLines()
    out.add(f"arms read {read_id}: {assigned}; {kept}", plain=True)
    if not assigned_any(counts):
        out.add(
            "  no trace was assigned to either arm, so no re-test can use this read; it is kept "
            "with each trace's reason, which `calibrated-agent-evaluation audit report` lists. "
            "Check the window and the runtime, and any --applied-bundle-attribute or "
            "--applied-bundle-require value",
            plain=True,
        )
    for arm in ("C", "T1"):
        out.add(
            f"  {arm}: {counts.get(f'{arm}.traces', 0)} trace(s), "
            f"{counts.get(f'{arm}.runtime_sessions', 0)} runtime session(s), "
            f"{counts.get(f'{arm}.without_session', 0)} without a session"
        )
    out.add(
        f"  refused {counts.get('refused', 0)} (shared source id "
        f"{counts.get('refused.shared_id', 0)}, half-stamped "
        f"{counts.get('refused.half_stamped', 0)}), unassigned {counts.get('unassigned', 0)}, "
        f"other experiment {counts.get('other-experiment', 0)}, unread {counts.get('unread', 0)}"
    )
    others = list(arns_seen)
    if counts.get("other-experiment", 0) and others:
        out.add(f"  experiments seen: {', '.join(others)}")
    if counts.get("content_missing", 0):
        out.add(
            f"  {counts['content_missing']} trace(s) came back without their message content, "
            "which the ingest refuses; their arms were read from their spans' stamps, and they "
            "cannot be replayed or re-tested from this window"
        )
    if missing_from_store is not None:
        out.add(
            f"  {len(missing_from_store)} assigned trace id(s) not in {store} "
            f"(read path {path}, re-key sessions {'on' if rekey_sessions else 'off'})"
            + (f": {', '.join(missing_from_store)}" if missing_from_store else ""),
            plain=True,
        )
    return out


def assigned_any(counts: Mapping[str, int]) -> bool:
    """Whether an arms read's counts assign at least one trace to an arm."""
    return counts.get("C.traces", 0) + counts.get("T1.traces", 0) > 0


AppliedBundle = Literal["none", "version-named", "version-and-value"]


@dataclass(frozen=True)
class ReadSummary:
    """The traffic counts of one stored arms read, and how far it checked the applied bundle."""

    read_id: str | None
    counts: dict[str, int] = field(default_factory=dict)
    applied_bundle_checked: AppliedBundle = "none"


def read_summary(assignments: Sequence[ArmAssignment]) -> ReadSummary:
    """The one place a stored read's assignments become the counts a report prints."""
    from calibrated_agent_evaluation.agentcore.arms import arm_counts

    if not assignments:
        return ReadSummary(read_id=None)
    first = assignments[0]
    # A required value without the version attribute doesn't show which version the agent ran,
    # so only the version attribute moves the setting off "none".
    applied: AppliedBundle = (
        "none"
        if first.applied_bundle_attribute is None
        else "version-and-value"
        if first.applied_bundle_require
        else "version-named"
    )
    return ReadSummary(
        read_id=first.read_id, counts=arm_counts(assignments), applied_bundle_checked=applied
    )


def _sample_warnings(claim: AbTestClaimRecord, counts: Mapping[str, int]) -> list[str]:
    """A warning per arm whose AgentCore sampleSize is above the sessions the arms read counted."""
    lines: list[str] = []
    for arm in ("C", "T1"):
        sizes = [
            s.sample_size
            for c in claim.evaluator_claims
            for s in (c.control, *c.variants)
            if s.variant_name == arm
        ]
        sessions = counts.get(f"{arm}.runtime_sessions", 0)
        if sizes and max(sizes) > sessions:
            lines.append(
                f"    warning: AgentCore's sampleSize for {arm} ({max(sizes)}) is above the "
                f"{sessions} runtime session(s) this arms read counted, so the claim counts "
                "sessions the read did not see: outside its window, or another test's on the "
                "same online evaluation configuration"
            )
    return lines


def _shared_config_lines(
    claim: AbTestClaimRecord, others: Sequence[AbTestClaimRecord]
) -> list[str]:
    """A note per online evaluation configuration another stored A/B test's claim also names."""
    lines: list[str] = []
    for arn in claim.evaluation_config_arns:
        sharing = sorted(
            {
                o.ab_test_id
                for o in others
                if o.ab_test_id != claim.ab_test_id and arn in o.evaluation_config_arns
            }
        )
        if sharing:
            lines.append(
                f"  note: A/B test(s) {', '.join(sharing)} also evaluate through online "
                f"evaluation configuration {arn}; if their variant names match this test's, "
                "AgentCore's figures for an arm may include their sessions"
            )
    return lines


def _traffic_lines(claim: AbTestClaimRecord, summary: ReadSummary) -> list[str]:
    if summary.read_id is None:
        return [
            "  traffic: no arms read is stored (`calibrated-agent-evaluation audit arms` records "
            "one)"
        ]
    counts = summary.counts
    lines = [
        f"  traffic in arms read {summary.read_id} (counted by Calibrated Agent Evaluation, not "
        "tested):"
    ]
    for arm in ("C", "T1"):
        samples = [
            f"{s.sample_size}"
            for c in claim.evaluator_claims
            for s in (c.control, *c.variants)
            if s.variant_name == arm
        ]
        beside = (
            f"; AgentCore sampleSize {', '.join(samples)} (the number of sessions evaluated)"
            if samples
            else ""
        )
        lines.append(
            f"    {arm}: {counts.get(f'{arm}.traces', 0)} trace(s) in "
            f"{counts.get(f'{arm}.runtime_sessions', 0)} runtime session(s){beside}"
        )
    lines.extend(_sample_warnings(claim, counts))
    lines.append(
        f"    traces without a runtime session: "
        f"{sum(counts.get(f'{arm}.without_session', 0) for arm in ('C', 'T1'))}"
    )
    lines.append(
        f"    refused {counts.get('refused', 0)} (shared source id "
        f"{counts.get('refused.shared_id', 0)}, half-stamped "
        f"{counts.get('refused.half_stamped', 0)}), unassigned {counts.get('unassigned', 0)}, "
        f"other experiment {counts.get('other-experiment', 0)}, unread {counts.get('unread', 0)}"
    )
    if summary.applied_bundle_checked == "none":
        lines.append("    the agent's use of each arm's bundle was not checked")
    elif summary.applied_bundle_checked == "version-named":
        lines.append(
            "    a matching bundle version shows only that the agent named it; whether the bundle "
            "was applied was not checked"
        )
    return lines


def recommendation_lines(record: RecommendationClaimRecord) -> list[str]:
    """The vendor-claim block for one recommendation read, every line."""
    return recommendation_output(record).lines


def recommendation_output(record: RecommendationClaimRecord) -> AuditLines:
    """The vendor-claim block for one recommendation read.

    Plain output prints the heading, the recommendation's type, state and read time, and that it
    has no result bundle version or an error when it has; the bundles and texts are explained.
    """
    out = AuditLines()
    out.add(VENDOR_CLAIM_HEADING, plain=True)
    out.add(
        f"  recommendation {record.recommendation_id} ({record.name}): {record.type}, status "
        f"{record.status}",
        plain=True,
    )
    out.add(f"  read at {record.read_at}; claim record {record.record_id}", plain=True)
    if record.input_bundle is not None:
        bundle = record.input_bundle
        out.add(f"  input: bundle {bundle.bundle_arn} version {bundle.version_id}")
    else:
        out.add(f"  input: {len(record.input_inline)} inline text(s), no bundle version")
    if record.result_bundle is not None:
        bundle = record.result_bundle
        parents = ", ".join(bundle.parent_version_ids) or "none"
        out.add(
            f"  result: bundle version {bundle.version_id} (parents {parents}, created by "
            f"{bundle.created_by or 'unknown'})"
        )
    else:
        out.add("  result: no bundle version", plain=True)
    for text in record.explanations:
        who = f"tool {text.tool_name}" if text.tool_name else "the system prompt"
        out.add(f"  explanation for {who}: {text.length} characters")
    out.add(f"  agent traces: {record.traces_source}")
    if record.error_code:
        out.add(f"  error: {record.error_code}", plain=True)
    return out


_UNITS = (
    "Units: AgentCore measures a per-session mean evaluator score on live traffic; Calibrated "
    "Agent Evaluation "
    "measures a paired per-input failure verdict on a held-out replay"
)


def _p(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4g}"


def _point(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _calibrated_agent_evaluation_lines(audit: AuditRecord, improve: ImproveRecord) -> list[str]:
    effect = improve.paired.effect
    level = f"{effect.level:.0%} {effect.sided}"
    lines = [
        "Calibrated Agent Evaluation re-test (paired McNemar on one held-out replay, Holm guard "
        "panel)",
        f"  verdict: {improve.verdict} (improve record {improve.improve_id}, audit "
        f"{audit.audit_id})",
        f"  target {audit.target_metric!r}, rater {audit.target_rater}; registered minimum "
        f"reduction {audit.target_success_threshold:.2f}",
        f"  McNemar {improve.paired.method}, {improve.paired.n_discordant} discordant pair(s), "
        f"p {_p(improve.paired.p_value)}",
        f"  effect on the fail rate (after - before) {_point(effect.point)} "
        f"[{effect.lo:.3f}, {effect.hi:.3f}] ({level}, {effect.method})",
        f"  guard panel: {improve.panel.method}, alpha 0.05, m={improve.panel.m}",
    ]
    for mode, rater in sorted(audit.guard_modes.items()):
        lines.append(f"    guard {mode!r}, rater {rater}")
    lines.append(
        "  not guarded: "
        + (
            ", ".join(audit.unguarded_modes)
            if audit.unguarded_modes
            else "no labelled mode (a mode no label names is not listed)"
        )
    )
    order = ", ".join(f"{k} {v}" for k, v in sorted(audit.prereg_order.items())) or "not recorded"
    lines.append(f"  pre-registration frozen at {audit.prereg_frozen_at}: {order}")
    for reason in improve.reasons:
        lines.append(f"  reason: {reason}")
    if audit.development_log_groups:
        lines.append(
            f"  development source log groups: {', '.join(audit.development_log_groups)}; "
            f"read: {', '.join(audit.development_groups_read)}"
        )
    return lines


def render_report(
    claim: AbTestClaimRecord | RecommendationClaimRecord,
    summary: ReadSummary,
    *,
    audit: AuditRecord | None = None,
    improve: ImproveRecord | None = None,
    retest_hint: str = "calibrated-agent-evaluation audit retest",
    other_claims: Sequence[AbTestClaimRecord] = (),
) -> list[str]:
    """The side-by-side report: AgentCore's claim, and the library's re-test when one is stored.

    ``other_claims`` are the root's other stored A/B claim records; one of another test that
    names the same online evaluation configuration is noted under the claim.
    """
    if isinstance(claim, AbTestClaimRecord):
        lines = [
            *claim_lines(claim),
            *_shared_config_lines(claim, other_claims),
            *_traffic_lines(claim, summary),
        ]
    else:
        lines = recommendation_lines(claim)
    lines.append(_UNITS)
    if audit is not None and improve is not None:
        lines += _calibrated_agent_evaluation_lines(audit, improve)
    else:
        lines.append(f"No re-test is stored for this subject; `{retest_hint}` makes one.")
    return lines
