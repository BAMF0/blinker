"""Pydantic-AI agent that verifies whether two bugs are duplicates.

Given a candidate pair (from k-NN / blocking), the agent decides:
  - ``duplicate``: True if the two bugs describe the same underlying issue.
  - ``confidence``: 0..1 — how sure the agent is.
  - ``reason``: short rationale (stored on ClusterMembership for audit).

OpenRouter is the model provider. The model id is configurable via
``OPENROUTER_CHAT_MODEL`` in settings.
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


class Verdict(BaseModel):
    """Structured output of the verify agent."""

    duplicate: bool = Field(
        description="True if the two bugs describe the same underlying issue."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="How confident the agent is (0..1).",
    )
    reason: str = Field(
        description="One-sentence rationale for the decision."
    )


@dataclass(slots=True, frozen=True)
class BugSnapshot:
    """Detached, minimal view of a Bug for the agent prompt.

    Kept separate from the ORM model so the agent never touches the session.
    """

    source: str
    source_id: str
    title: str
    body: str | None
    package: str | None


def _bug_snapshot(bug: Bug) -> BugSnapshot:
    return BugSnapshot(
        source=bug.source.value,
        source_id=bug.source_id,
        title=bug.title,
        body=bug.body,
        package=bug.package,
    )


_VERIFY_INSTRUCTIONS = """\
You are a bug triage assistant for an Ubuntu package bug consolidation system.

Two bugs from different trackers (Launchpad and/or GitHub) have been flagged
as potential duplicates by a vector similarity + blocking-key heuristic. Your
job is to decide whether they truly describe the same underlying issue.

Consider:
- Are the symptoms, stack traces, or error messages the same or very similar?
- Do they affect the same component / feature / code path?
- Could they be the same root cause even if worded differently?

Be conservative: if there is not enough information to be confident, return
duplicate=False with a lower confidence. Two bugs are duplicates only if they
describe the SAME underlying problem — not merely the same general area.
"""


def _format_bug(snapshot: BugSnapshot) -> str:
    body = (snapshot.body or "(no description)").strip()
    if len(body) > 2000:
        body = body[:2000] + "…[truncated]"
    return (
        f"[{snapshot.source} #{snapshot.source_id}]"
        f"{' (' + snapshot.package + ')' if snapshot.package else ''}\n"
        f"Title: {snapshot.title}\n"
        f"Description:\n{body}"
    )


def build_agent(settings: Settings) -> Agent[None, Verdict]:
    """Construct the Pydantic-AI verify agent wired to OpenRouter."""
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for the verify agent. "
            "Set it in .env or the environment."
        )

    model = OpenAIChatModel(
        model_name=settings.openrouter_chat_model,
        provider=OpenRouterProvider(api_key=settings.openrouter_api_key),
    )
    return Agent(
        model=model,
        output_type=Verdict,
        instructions=_VERIFY_INSTRUCTIONS,
        name="blinker-dedup-verify",
        retries=1,
    )


def _build_prompt(a: BugSnapshot, b: BugSnapshot) -> str:
    return (
        "Compare these two bugs and decide if they are duplicates "
        "(same underlying issue):\n\n"
        f"--- Bug A ---\n{_format_bug(a)}\n\n"
        f"--- Bug B ---\n{_format_bug(b)}\n\n"
        "Return your verdict."
    )


def verify_pair(agent: Agent[None, Verdict], bug_a: Bug, bug_b: Bug) -> Verdict:
    """Run the agent synchronously on a single pair. Raises on LLM failure."""
    snap_a = _bug_snapshot(bug_a)
    snap_b = _bug_snapshot(bug_b)
    prompt = _build_prompt(snap_a, snap_b)
    result = agent.run_sync(user_prompt=prompt)
    return result.output


class BatchVerdict(BaseModel):
    """Structured output for a batch of pair verdicts."""

    verdicts: list[Verdict] = Field(
        description="One verdict per candidate pair, in the same order as the input."
    )


_BATCH_INSTRUCTIONS = """\
You are a bug triage assistant for an Ubuntu package bug consolidation system.

You will be shown several numbered candidate pairs of bugs. Each pair was
flagged as a potential duplicate by a vector similarity + blocking-key
heuristic. For every pair, decide whether the two bugs describe the same
underlying issue.

Return a JSON object with a "verdicts" array. The array must contain one
verdict per pair, in the same order as the pairs were presented. Each verdict
must have:
  - duplicate: bool
  - confidence: float in [0, 1]
  - reason: a one-sentence rationale

Be conservative: if there is not enough information to be confident, return
duplicate=False with a lower confidence. Two bugs are duplicates only if they
describe the SAME underlying problem — not merely the same general area.
"""


def build_batch_agent(settings: Settings) -> Agent[None, BatchVerdict]:
    """Construct the batched Pydantic-AI verify agent wired to OpenRouter."""
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for the verify agent. "
            "Set it in .env or the environment."
        )

    model = OpenAIChatModel(
        model_name=settings.openrouter_chat_model,
        provider=OpenRouterProvider(api_key=settings.openrouter_api_key),
    )
    return Agent(
        model=model,
        output_type=BatchVerdict,
        instructions=_BATCH_INSTRUCTIONS,
        name="blinker-dedup-verify-batch",
        retries=1,
    )


def _build_batch_prompt(pairs: list[tuple[BugSnapshot, BugSnapshot]]) -> str:
    lines = [
        "Compare the following bug pairs and decide for each whether they are "
        "duplicates (same underlying issue). Return one verdict per pair in order.",
        "",
    ]
    for i, (a, b) in enumerate(pairs, 1):
        lines.append(f"=== Pair {i} ===")
        lines.append("--- Bug A ---")
        lines.append(_format_bug(a))
        lines.append("")
        lines.append("--- Bug B ---")
        lines.append(_format_bug(b))
        lines.append("")
    lines.append("Return your verdicts as a JSON object with a 'verdicts' array.")
    return "\n".join(lines)


def verify_batch(
    agent: Agent[None, BatchVerdict],
    bug_pairs: list[tuple[Bug, Bug]],
) -> list[Verdict]:
    """Run the agent on a batch of pairs. Raises on LLM failure."""
    snapshots = [(_bug_snapshot(a), _bug_snapshot(b)) for a, b in bug_pairs]
    prompt = _build_batch_prompt(snapshots)
    result = agent.run_sync(user_prompt=prompt)
    verdicts = result.output.verdicts
    if len(verdicts) != len(bug_pairs):
        raise RuntimeError(
            f"Batch verdict count mismatch: expected {len(bug_pairs)}, got {len(verdicts)}"
        )
    return verdicts
