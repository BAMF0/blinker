"""Adversarial LLM agent for auditing dedup clusters + rejected pairs.

Evaluates existing clusters (finds false positives — bugs wrongly clustered
as duplicates) and rejected pairs (finds false negatives — missed duplicates).
Corrected labels are written to ``pair_verdicts`` and per-package thresholds
are adjusted in ``package_thresholds``.

Uses a stricter system prompt than the regular verify agent to encourage
critical evaluation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from blinker.config import Settings
    from blinker.models.bug import Bug

log = logging.getLogger(__name__)


class AuditVerdict(BaseModel):
    """Structured output of the audit agent."""

    duplicate: bool = Field(
        description="True if the two bugs are truly duplicates (same root cause)."
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(description="One-sentence rationale for the audit decision.")


class BatchAuditVerdict(BaseModel):
    """Batched audit verdicts."""

    verdicts: list[AuditVerdict]


_AUDIT_INSTRUCTIONS = """\
You are auditing a duplicate detection system. Your job is to critically
evaluate whether pairs of bugs that were previously classified as duplicates
or non-duplicates are actually correct.

Be SKEPTICAL. Two bugs are duplicates only if they describe the EXACT same
underlying problem — not merely the same general area, the same package,
or a similar symptom.

Key distinctions:
- Different versions of the same symptom are NOT necessarily duplicates
  (e.g. "upgrade fails on 18.04" vs "upgrade fails on 20.04" may have
  different root causes)
- Same error message in different contexts MAY or MAY NOT be duplicates
  (consider the root cause, not just the symptom)
- Apport-generated bugs with the same error template ARE duplicates if the
  underlying package error is the same

Return a JSON object with a "verdicts" array, one verdict per pair in order.
Each verdict must have:
  - duplicate: bool (True = they ARE duplicates)
  - confidence: float in [0, 1]
  - reason: a one-sentence rationale

When in doubt, lean towards duplicate=False (be conservative).
"""


def build_audit_agent(settings: Settings) -> Agent[None, BatchAuditVerdict]:
    """Construct the adversarial audit agent wired to OpenRouter."""
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for the audit agent."
        )

    model = OpenAIChatModel(
        model_name=settings.openrouter_chat_model,
        provider=OpenRouterProvider(api_key=settings.openrouter_api_key),
    )
    return Agent(
        model=model,
        output_type=BatchAuditVerdict,
        instructions=_AUDIT_INSTRUCTIONS,
        name="blinker-dedup-audit",
        retries=1,
    )


@dataclass(slots=True, frozen=True)
class _AuditBugSnapshot:
    source: str
    source_id: str
    title: str
    body: str


def _snapshot(bug: Bug) -> _AuditBugSnapshot:
    body = bug.body or ""
    if len(body) > 2000:
        body = body[:2000] + "..."
    return _AuditBugSnapshot(
        source=bug.source.value,
        source_id=bug.source_id,
        title=bug.title,
        body=body,
    )


def _format_bug(s: _AuditBugSnapshot) -> str:
    lines = [f"[{s.source} #{s.source_id}]"]
    lines.append(f"Title: {s.title}")
    if s.body:
        lines.append(f"Description: {s.body}")
    return "\n".join(lines)


def _build_audit_prompt(
    pairs: list[tuple[Bug, Bug]],
    context: str,
) -> str:
    """Build the audit prompt.

    Args:
        pairs: Bug pairs to evaluate.
        context: Description of what's being audited (e.g. "cluster members"
            or "rejected pairs that may be missed duplicates").
    """
    lines = [
        f"You are auditing {context}.",
        "For each pair, critically evaluate whether they are truly duplicates.",
        "",
    ]
    for i, (a, b) in enumerate(pairs, 1):
        lines.append(f"=== Pair {i} ===")
        lines.append("--- Bug A ---")
        lines.append(_format_bug(_snapshot(a)))
        lines.append("")
        lines.append("--- Bug B ---")
        lines.append(_format_bug(_snapshot(b)))
        lines.append("")
    lines.append("Return your verdicts as a JSON object with a 'verdicts' array.")
    return "\n".join(lines)


def audit_batch(
    agent: Agent[None, BatchAuditVerdict],
    bug_pairs: list[tuple[Bug, Bug]],
    context: str = "pairs that were previously classified",
) -> list[AuditVerdict]:
    """Run the audit agent on a batch of pairs."""
    prompt = _build_audit_prompt(bug_pairs, context)
    result = agent.run_sync(user_prompt=prompt)
    verdicts = result.output.verdicts
    if len(verdicts) != len(bug_pairs):
        raise RuntimeError(
            f"Audit verdict count mismatch: expected {len(bug_pairs)}, got {len(verdicts)}"
        )
    return verdicts
