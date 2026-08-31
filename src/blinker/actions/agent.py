"""Pydantic-AI agent that refines rule-generated action candidates.

The agent receives a cluster context and all candidate actions detected by
rules. It evaluates each candidate, may discard false positives, adjusts
priority/confidence, and writes a concise rationale. This mirrors the
:class:`~blinker.classify.categorize_agent` wiring pattern.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from blinker.actions.types import ActionCandidate, ClusterView, RefinedAction
from blinker.config import Settings
from blinker.models.action import ActionPriority, ActionType

log = logging.getLogger(__name__)


class RefinedActionItem(BaseModel):
    """LLM output for a single candidate action."""

    action_type: ActionType = Field(description="The action type being evaluated.")
    keep: bool = Field(description="Whether this action is warranted.")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence that this action is correct (0..1).",
    )
    rationale: str = Field(description="One-sentence rationale for the decision.")
    priority: ActionPriority = Field(
        default=ActionPriority.MEDIUM,
        description="Adjusted priority: high, medium, or low.",
    )


class ActionResult(BaseModel):
    """Structured output of the actions agent."""

    actions: list[RefinedActionItem] = Field(
        default_factory=list,
        description="Refined action items, one per input candidate.",
    )


@dataclass(slots=True)
class ClusterActionInput:
    """Detached cluster view for the agent prompt."""

    cluster_id: int
    package: str | None
    category: str | None
    rank_score: float
    rank_basis: str | None
    canonical_title: str
    canonical_body: str | None
    canonical_source: str
    member_summaries: list[str]
    candidates: list[ActionCandidate]


_ACTIONS_INSTRUCTIONS = """\
You are a bug triage assistant for an Ubuntu package. You will be shown a
cluster of bugs that have been identified as likely duplicates, along with a
list of candidate actions detected by automated rules.

For each candidate action:
1. Evaluate whether the action is warranted given the cluster context.
2. Set ``keep=false`` for actions that are not applicable, redundant, or
   likely false positives.
3. Provide a concise one-sentence rationale for your decision.
4. Assign a confidence (0..1) reflecting your certainty.
5. Adjust the priority (high/medium/low) based on severity, impact, and
   urgency. Reserve "high" for actions that should be done promptly.

Guidelines:
- ``mark_duplicate``: only keep if there are genuinely missing Launchpad
  duplicate_of links. If the canonical is from GitHub, this doesn't apply.
- ``forward_upstream``: keep if a Launchpad bug has a plausible upstream
  match or an upstream_repo is set.
- ``close_stale``: keep if the canonical is genuinely closed and members are
  genuinely open.
- ``prioritize``: keep only for high-impact clusters that need immediate
  attention. Dismiss if the cluster is low-severity or mostly resolved.
- ``request_info``: keep for bugs with very little useful content. Dismiss if
  the body, while short, contains enough signal (e.g. a clear traceback).
- ``split_cluster``: keep if the average confidence is genuinely low and the
  cluster likely contains false positives.
- ``merge_clusters``: keep if the cosine similarity is high and the two
  clusters plausibly represent the same root cause.

When multiple actions apply to the same cluster, consider whether they
conflict (e.g. ``split_cluster`` and ``mark_duplicate`` — if the cluster may
be wrong, don't suggest marking duplicates yet).
"""


def build_agent(settings: Settings) -> Agent[None, ActionResult]:
    """Construct the Pydantic-AI actions agent wired to OpenRouter."""
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for action refinement. "
            "Set it in .env or run with --dry-run."
        )

    model = OpenAIChatModel(
        model_name=settings.openrouter_chat_model,
        provider=OpenRouterProvider(api_key=settings.openrouter_api_key),
    )
    return Agent(
        model=model,
        output_type=ActionResult,
        instructions=_ACTIONS_INSTRUCTIONS,
        name="blinker-actions",
        retries=1,
    )


def _build_input(
    cluster: ClusterView, candidates: list[ActionCandidate]
) -> ClusterActionInput:
    """Build a detached prompt input from a cluster and its candidates."""
    canonical = cluster.canonical
    member_summaries: list[str] = []
    for m in cluster.members:
        summary = f"[{m.source} #{m.source_id}] {m.title}"
        if m.status:
            summary += f" (status={m.status})"
        member_summaries.append(summary)

    return ClusterActionInput(
        cluster_id=cluster.cluster_id,
        package=cluster.package,
        category=cluster.category,
        rank_score=cluster.rank_score,
        rank_basis=cluster.rank_basis,
        canonical_title=canonical.title if canonical else "Unknown",
        canonical_body=canonical.body if canonical else None,
        canonical_source=canonical.source if canonical else "unknown",
        member_summaries=member_summaries,
        candidates=candidates,
    )


def _format_input(inp: ClusterActionInput) -> str:
    body = (inp.canonical_body or "(no description)").strip()
    if len(body) > 1500:
        body = body[:1500] + "…[truncated]"

    lines = [
        f"Package: {inp.package or 'unknown'}",
        f"Cluster ID: {inp.cluster_id}",
        f"Category: {inp.category or 'Uncategorized'}",
        f"Rank score: {inp.rank_score:.1f}",
        f"Rank basis: {inp.rank_basis or 'N/A'}",
        "",
        f"Canonical bug [{inp.canonical_source}]: {inp.canonical_title}",
        "Canonical description:",
        body,
        "",
        f"Other members ({len(inp.member_summaries)}):",
    ]
    for s in inp.member_summaries[:8]:
        lines.append(f"- {s}")
    if len(inp.member_summaries) > 8:
        lines.append(f"… and {len(inp.member_summaries) - 8} more")

    lines.append("")
    lines.append("Candidate actions:")
    for i, c in enumerate(inp.candidates, 1):
        lines.append(
            f"  {i}. type={c.action_type.value}, "
            f"priority={c.rule_priority.value}, "
            f"reason={c.rule_reason}"
        )
    return "\n".join(lines)


def refine_actions(
    agent: Agent[None, ActionResult],
    cluster: ClusterView,
    candidates: list[ActionCandidate],
) -> list[RefinedAction]:
    """Run the agent on a cluster's candidates. Returns refined actions.

    Falls back to rule-only output (keep all, confidence=0.5) if the agent
    fails.
    """
    if not candidates:
        return []

    inp = _build_input(cluster, candidates)
    prompt = _format_input(inp)
    try:
        result = agent.run_sync(user_prompt=prompt)
        action_result: ActionResult = result.output
    except Exception as exc:
        log.warning("actions agent failed for cluster %d: %s", cluster.cluster_id, exc)
        return _rule_fallback(cluster, candidates)

    refined: list[RefinedAction] = []
    for item in action_result.actions:
        # Match the LLM output back to the original candidate by action_type.
        candidate = next(
            (c for c in candidates if c.action_type == item.action_type), None
        )
        if candidate is None or not item.keep:
            continue
        refined.append(
            RefinedAction(
                action_type=item.action_type,
                cluster_id=candidate.cluster_id,
                target_cluster_id=candidate.target_cluster_id,
                bug_id=candidate.bug_id,
                priority=item.priority,
                confidence=item.confidence,
                rationale=item.rationale,
                details=candidate.details,
            )
        )
    return refined


def _rule_fallback(
    cluster: ClusterView, candidates: list[ActionCandidate]
) -> list[RefinedAction]:
    """Convert rule candidates to refined actions without LLM input."""
    return [
        RefinedAction(
            action_type=c.action_type,
            cluster_id=c.cluster_id,
            target_cluster_id=c.target_cluster_id,
            bug_id=c.bug_id,
            priority=c.rule_priority,
            confidence=0.0,
            rationale=c.rule_reason,
            details=c.details,
        )
        for c in candidates
    ]
