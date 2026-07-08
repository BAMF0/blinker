"""Shared text utilities (apport stripping, traceback extraction).

Extracted from ``dedup/prefilter.py`` so the actions rules can reuse the same
apport-stripping logic without coupling to the pre-filter module.
"""
from __future__ import annotations

import re

# ---- Apport metadata stripping ---------------------------------------------

_APORT_METADATA_FIELDS = [
    "ProblemType", "DistroRelease", "Package", "Uname", "ApportVersion",
    "Architecture", "CasperMD5CheckResult", "CurrentDesktop", "Date",
    "InstallationDate", "InstallationMedia", "PackageArchitecture",
    "ProcEnviron", "SourcePackage", "UpgradeStatus", "NonfreeKernelModules",
    "ProcVersion", "ProcVersionSignature", "ProcCmdline", "ProcCpuinfo",
    "ProcCpuinfoMinimal", "ProcInterrupts", "EcryptfsInUse", "UserGroups",
    "Tty", "UdevDb", "MachineType", "PciDisplay", "DkmsStatus", "RfKill",
    "PulseList", "RelatedPackageVersions", "UnreportableReason",
    "AptOrdering", "Dependencies", "Df", "Dmesg", "Tags", "ProcStatus",
    "CrashCounter", "HibernationDevice", "Lspci", "Lsusb",
]
# ErrorMessage and Title are deliberately NOT stripped — they contain the
# actual error text that connects apport-generated duplicates.
_APORT_RE = re.compile(
    r"^(?:" + "|".join(_APORT_METADATA_FIELDS) + r"):\s.*(?:\n[ \t].*)*",
    re.MULTILINE,
)


def strip_apport(text: str | None) -> str:
    """Remove apport metadata fields from body text, keeping ErrorMessage."""
    if not text:
        return ""
    return _APORT_RE.sub("", text)


# ---- Traceback / error extraction ------------------------------------------

_TRACE_PATTERNS = [
    r"Traceback \(most recent call last\):.*?(?=\n\S|\Z)",
    r"thread 'main' panicked at.*",
    r"Command '.*?' returned non-zero exit status \d+",
    r"subprocess installed .*? script returned error exit status \d+",
    r"make: \*\*\* \[.*?\] Error \d+",
    r"DKMS.*?ERROR.*",
    r"^(?:FATAL|PANIC|SIGSEGV):.*",
    r"^(?:Error|ERROR):.*",
    r"LdbError.*",
    r"CalledProcessError.*",
]
_TRACE_RE = re.compile("|".join(_TRACE_PATTERNS), re.MULTILINE | re.DOTALL)


def extract_traceback(body: str | None) -> str:
    """Extract error/traceback text from a bug body.

    Returns concatenated matches or empty string if none found.
    """
    if not body:
        return ""
    matches = _TRACE_RE.findall(body)
    return "\n".join(matches) if matches else ""
