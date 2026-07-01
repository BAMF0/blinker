"""Pydantic-AI agent that categorizes a duplicate cluster.

The agent is given the canonical bug and a sample of member bugs; it returns
one of the taxonomy categories, a free-form subcategory, confidence, and a
short rationale. The result is written both to the Cluster row and to the
Categorization table for auditability.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from blinker.classify.taxonomy import CATEGORIES
from blinker.config import Settings
from blinker.models.bug import Bug
from blinker.models.cluster import Cluster

log = logging.getLogger(__name__)


class CategoryResult(BaseModel):
    """Structured output of the classify agent."""

    category: str = Field(
        description="The most appropriate category from the provided taxonomy."
    )
    subcategory: str | None = Field(
        default=None,
        description="More specific label, e.g. 'segfault-on-startup' or 'memory-leak'."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the categorization (0..1).",
    )
    rationale: str = Field(
        description="One-sentence rationale explaining the choice."
    )


@dataclass(slots=True)
class ClusterInput:
    """Minimal, detached cluster view for the agent prompt."""

    cluster_id: int
    package: str | None
    canonical_title: str
    canonical_body: str | None
    member_titles: list[str]


def _build_taxonomy_block() -> str:
    return "\n".join(f"- {c}" for c in CATEGORIES)


_CATEGORIZE_INSTRUCTIONS = f"""\
You are a bug triage assistant for an Ubuntu package. You will be shown a group
of bugs that have been clustered as likely duplicates. Choose the single best
category for the group from the following taxonomy. If none fit well, choose
"Other".

Allowed categories:
{_build_taxonomy_block()}

Guidelines:
- Prefer "Crash / Segfault" for fatal exits, SIGSEGV, aborts, panics.
- Prefer "Performance / Memory" for leaks, slowness, high CPU/RAM.
- Prefer "Feature Request" for enhancement requests.
- Prefer "UI / UX" for theming, display, accessibility issues.
- Prefer "Packaging / Dependencies" for install, upgrade, dependency issues.
- Provide a concise subcategory like "segfault-on-startup" or "memory-leak".
- Confidence should reflect ambiguity: high when the title/body are clear,
  lower when the bug is vague.
"""


def build_agent(settings: Settings) -> Agent[None, CategoryResult]:
    """Construct the Pydantic-AI classify agent wired to OpenRouter."""
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for categorization. Set it in .env."
        )

    model = OpenAIChatModel(
        model_name=settings.openrouter_chat_model,
        provider=OpenRouterProvider(api_key=settings.openrouter_api_key),
    )
    return Agent(
        model=model,
        output_type=CategoryResult,
        instructions=_CATEGORIZE_INSTRUCTIONS,
        name="blinker-classify",
        retries=1,
    )


def cluster_input(canonical: Bug, members: list[Bug]) -> ClusterInput:
    """Build a detached prompt input from a cluster."""
    titles = [b.title for b in members if b.id != canonical.id]
    return ClusterInput(
        cluster_id=canonical.cluster_id or -1,
        package=canonical.package,
        canonical_title=canonical.title,
        canonical_body=canonical.body,
        member_titles=titles,
    )


def _format_cluster_input(inp: ClusterInput) -> str:
    body = (inp.canonical_body or "(no description)").strip()
    if len(body) > 1500:
        body = body[:1500] + "…[truncated]"
    lines = [
        f"Package: {inp.package or 'unknown'}",
        f"Cluster size: {len(inp.member_titles) + 1}",
        "",
        f"Canonical bug title: {inp.canonical_title}",
        "Canonical bug description:",
        body,
        "",
        "Other member titles:",
    ]
    for title in inp.member_titles[:5]:
        lines.append(f"- {title}")
    if len(inp.member_titles) > 5:
        lines.append(f"… and {len(inp.member_titles) - 5} more")
    return "\n".join(lines)


def categorize_cluster(
    agent: Agent[None, CategoryResult],
    cluster: Cluster,
    canonical: Bug,
    members: list[Bug],
) -> CategoryResult:
    """Run the agent on a single cluster."""
    inp = cluster_input(canonical, members)
    prompt = _format_cluster_input(inp)
    result = agent.run_sync(user_prompt=prompt)
    return result.output
