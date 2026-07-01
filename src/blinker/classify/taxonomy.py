"""Category taxonomy used by the classify agent.

These are deliberately broad buckets that an LLM can assign consistently.
The constants are used in prompts and stored in the database.
"""
from __future__ import annotations


class Category:
    CRASH = "Crash / Segfault"
    BUILD = "Build / Compilation"
    PACKAGING = "Packaging / Dependencies"
    NETWORKING = "Networking"
    UI_UX = "UI / UX"
    PERFORMANCE = "Performance / Memory"
    CONFIGURATION = "Configuration"
    SECURITY = "Security"
    DOCUMENTATION = "Documentation"
    FEATURE = "Feature Request"
    OTHER = "Other"


CATEGORIES: list[str] = [
    Category.CRASH,
    Category.BUILD,
    Category.PACKAGING,
    Category.NETWORKING,
    Category.UI_UX,
    Category.PERFORMANCE,
    Category.CONFIGURATION,
    Category.SECURITY,
    Category.DOCUMENTATION,
    Category.FEATURE,
    Category.OTHER,
]
