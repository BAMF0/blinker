"""CPU-based ML pre-filter for dedup candidate pairs.

Reduces the number of pairs sent to the LLM verifier by applying:
1. TF-IDF cosine gates (title, body, traceback) — lexical specificity filters
2. Combined score floor — penalizes one-metric-wonders (high embedding, low TF-IDF)
3. Logistic regression classifier — auto-accept/reject high-confidence pairs

The classifier auto-trains on historical ``pair_verdicts`` + Launchpad
``duplicate_of`` links at the start of each run. No model files persisted —
training is in-process and takes <100ms for typical datasets.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from sqlmodel import Session, select

from blinker.config import Settings
from blinker.dedup.blocking import _TRACES, _tokenize_with_versions
from blinker.dedup.candidates import BugRef, CandidatePair
from blinker.dedup.clusterer import VerifiedPair
from blinker.dedup.similarity import lexical_similarity
from blinker.models.bug import Bug, BugSource
from blinker.models.pair_verdict import PairVerdict

log = logging.getLogger(__name__)

# ---- Apport metadata stripping ---------------------------------------------

_APPORT_METADATA_FIELDS = [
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
_APPORT_RE = re.compile(
    r"^(?:" + "|".join(_APPORT_METADATA_FIELDS) + r"):\s.*(?:\n[ \t].*)*",
    re.MULTILINE,
)


def _strip_apport(text: str | None) -> str:
    """Remove apport metadata fields from body text, keeping ErrorMessage."""
    if not text:
        return ""
    return _APPORT_RE.sub("", text)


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


def _extract_traceback(body: str | None) -> str:
    """Extract error/traceback text from a bug body.

    Returns concatenated matches or empty string if none found.
    """
    if not body:
        return ""
    matches = _TRACE_RE.findall(body)
    return "\n".join(matches) if matches else ""


# ---- TF-IDF Gate ------------------------------------------------------------


class TfidfGate:
    """Builds separate TF-IDF vectorizers for titles, bodies, and tracebacks.

    Titles are short and focused — good for k-NN. Bodies are noisy (code,
    paths, apport) so they're cleaned first. Tracebacks are extracted
    separately to catch "different symptom, same root cause" duplicates.
    """

    def __init__(self, refs: list[BugRef], top_k: int = 10) -> None:
        self._id_to_idx: dict[int, int] = {}
        titles: list[str] = []
        bodies: list[str] = []
        tracebacks: list[str] = []

        for i, ref in enumerate(refs):
            self._id_to_idx[ref.id] = i
            titles.append(ref.title or "")
            bodies.append(_strip_apport(ref.body))
            tracebacks.append(_extract_traceback(ref.body))

        tokenizer = _tokenize_with_versions
        self._title_vec = TfidfVectorizer(
            tokenizer=tokenizer, token_pattern=None, preprocessor=lambda x: x
        )
        self._body_vec = TfidfVectorizer(
            tokenizer=tokenizer, token_pattern=None, preprocessor=lambda x: x
        )
        self._trace_vec = TfidfVectorizer(
            tokenizer=tokenizer, token_pattern=None, preprocessor=lambda x: x
        )

        self._title_matrix = self._title_vec.fit_transform(titles) if any(_tokenize_with_versions(t) for t in titles) else None
        if self._title_matrix is None:
            self._title_vec = None
        # Body vectorizer may fail if all bodies are empty/stopwords-only
        try:
            self._body_matrix = self._body_vec.fit_transform(bodies)
        except ValueError:
            self._body_matrix = None
            self._body_vec = None
        # Traceback matrix: only fit if we have non-empty tracebacks
        self._has_tracebacks = any(t.strip() for t in tracebacks)
        if self._has_tracebacks:
            self._trace_matrix = self._trace_vec.fit_transform(tracebacks)
        else:
            self._trace_matrix = None

        # TF-IDF k-NN on titles (cleaner signal for neighborhood)
        self._knn_top_k = min(top_k, len(refs) - 1) if len(refs) > 1 else 0
        self._knn: NearestNeighbors | None = None
        if self._knn_top_k > 0 and self._title_matrix is not None:
            self._knn = NearestNeighbors(
                n_neighbors=min(self._knn_top_k + 1, len(refs)),
                metric="cosine",
                algorithm="brute",
            )
            self._knn.fit(self._title_matrix)

        # Precompute IDF threshold for high-IDF token features
        self._idf_threshold: float = 0.0
        if self._body_vec is not None:
            idf_array = self._body_vec.idf_
            if idf_array is not None and len(idf_array) > 0:
                self._idf_threshold = float(np.percentile(idf_array, 75))

    def _cos(self, matrix, a_id: int, b_id: int) -> float:
        if matrix is None:
            return 0.0
        idx_a = self._id_to_idx.get(a_id)
        idx_b = self._id_to_idx.get(b_id)
        if idx_a is None or idx_b is None:
            return 0.0
        sim = cosine_similarity(matrix[idx_a], matrix[idx_b])
        return float(sim[0, 0])

    def cosine_title(self, a_id: int, b_id: int) -> float:
        return self._cos(self._title_matrix, a_id, b_id)

    def cosine_body(self, a_id: int, b_id: int) -> float:
        return self._cos(self._body_matrix, a_id, b_id)

    def cosine_traceback(self, a_id: int, b_id: int) -> float:
        if not self._has_tracebacks:
            return 0.0
        return self._cos(self._trace_matrix, a_id, b_id)

    def max_tfidf(self, a_id: int, b_id: int) -> float:
        return max(
            self.cosine_title(a_id, b_id),
            self.cosine_body(a_id, b_id),
            self.cosine_traceback(a_id, b_id),
        )

    def tfidf_knn_rank(self, a_id: int, b_id: int) -> int:
        """Return rank of b_id in a_id's TF-IDF title k-NN (0-indexed).

        Returns ``top_k + 1`` if b_id is not in a_id's neighborhood.
        """
        if self._knn is None:
            return self._knn_top_k + 1
        idx_a = self._id_to_idx.get(a_id)
        if idx_a is None:
            return self._knn_top_k + 1
        _, indices = self._knn.kneighbors(self._title_matrix[idx_a])
        neighbors = indices[0]
        idx_b = self._id_to_idx.get(b_id)
        if idx_b is None:
            return self._knn_top_k + 1
        for rank, nb_idx in enumerate(neighbors):
            if nb_idx == idx_b:
                return rank
        return self._knn_top_k + 1

    def high_idf_tokens(self, bug_id: int) -> set[str]:
        """Return tokens from combined title+body that are in the top-25% IDF."""
        if self._body_vec is None or self._body_matrix is None:
            return set()
        idx = self._id_to_idx.get(bug_id)
        if idx is None:
            return set()
        row = self._body_matrix[idx]
        # Get feature names for non-zero entries
        feature_names = self._body_vec.get_feature_names_out()
        indices = row.nonzero()[1]
        tokens: set[str] = set()
        for fi in indices:
            idf = self._body_vec.idf_[fi]
            if idf >= self._idf_threshold:
                tokens.add(feature_names[fi])
        return tokens


# ---- Feature extraction -----------------------------------------------------


def _dice_coefficient(set_a: set[str], set_b: set[str]) -> float:
    """Dice coefficient: 2|A∩B| / (|A|+|B|). Better than Jaccard for size mismatch."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    return (2.0 * intersection) / (len(set_a) + len(set_b))


def _token_count(text: str | None) -> int:
    if not text:
        return 0
    return len(_tokenize_with_versions(text))


def _has_traceback(body: str | None) -> bool:
    if not body:
        return False
    return bool(_TRACES.search(body))


def extract_features(
    ref_a: BugRef,
    ref_b: BugRef,
    embedding_cosine: float,
    tfidf_title_cosine: float,
    tfidf_body_cosine: float,
    tfidf_traceback_cosine: float,
    tfidf_knn_rank: int,
    gate: TfidfGate,
) -> np.ndarray:
    """Compute the 14-feature vector for a candidate pair.

    All features are package-agnostic — no hardcoded token patterns.
    """
    max_tfidf = max(tfidf_title_cosine, tfidf_body_cosine, tfidf_traceback_cosine)
    combined_score = embedding_cosine * max_tfidf

    title_tokens_a = set(_tokenize_with_versions(ref_a.title or ""))
    title_tokens_b = set(_tokenize_with_versions(ref_b.title or ""))
    lexical_overlap = _dice_coefficient(title_tokens_a, title_tokens_b)

    title_len_a = len(title_tokens_a)
    title_len_b = len(title_tokens_b)
    title_len_ratio = (
        min(title_len_a, title_len_b) / max(title_len_a, title_len_b)
        if max(title_len_a, title_len_b) > 0
        else 0.0
    )

    body_a = _strip_apport(ref_a.body)
    body_b = _strip_apport(ref_b.body)
    body_len_a = len(body_a)
    body_len_b = len(body_b)
    body_len_ratio = (
        min(body_len_a, body_len_b) / max(body_len_a, body_len_b)
        if max(body_len_a, body_len_b) > 0
        else 0.0
    )

    high_idf_a = gate.high_idf_tokens(ref_a.id)
    high_idf_b = gate.high_idf_tokens(ref_b.id)
    if high_idf_a or high_idf_b:
        high_idf_overlap = len(high_idf_a & high_idf_b) / len(high_idf_a | high_idf_b)
        high_idf_exclusive = (
            len(high_idf_a ^ high_idf_b) / (len(high_idf_a) + len(high_idf_b))
        )
    else:
        high_idf_overlap = 0.0
        high_idf_exclusive = 0.0

    same_source = 1.0 if ref_a.source == ref_b.source else 0.0
    same_package = 1.0 if ref_a.package == ref_b.package else 0.0
    both_traceback = 1.0 if _has_traceback(ref_a.body) and _has_traceback(ref_b.body) else 0.0

    return np.array([
        embedding_cosine,         # 1
        tfidf_title_cosine,       # 2
        tfidf_body_cosine,        # 3
        combined_score,           # 4
        lexical_overlap,          # 5
        title_len_ratio,          # 6
        body_len_ratio,           # 7
        high_idf_overlap,         # 8
        high_idf_exclusive,       # 9
        same_source,              # 10
        same_package,             # 11
        both_traceback,           # 12
        tfidf_knn_rank,           # 13
        tfidf_traceback_cosine,   # 14
    ], dtype=np.float64)


# ---- Pair Classifier --------------------------------------------------------


class PairClassifier:
    """Logistic regression classifier trained on historical verdicts.

    Auto-trains in-process each run. No model files persisted — always uses
    the latest verdicts. Training on ~5k samples × 14 features takes <100ms.
    """

    def __init__(self) -> None:
        self.model: LogisticRegression | None = None
        self.sample_count: int = 0

    def train(
        self,
        session: Session,
        gate: TfidfGate,
        settings: Settings,
    ) -> int:
        """Train on all pair_verdicts + Launchpad duplicate links.

        Returns sample count. Sets ``model = None`` if insufficient data.
        """
        # Load LLM verdicts
        verdicts = session.exec(select(PairVerdict)).all()
        labels: list[bool] = []
        feature_list: list[np.ndarray] = []

        for v in verdicts:
            bug_a = session.get(Bug, v.bug_a_id)
            bug_b = session.get(Bug, v.bug_b_id)
            if bug_a is None or bug_b is None:
                continue
            ref_a = _bug_to_ref(bug_a)
            ref_b = _bug_to_ref(bug_b)
            emb_cos = _estimate_embedding_cosine(bug_a, bug_b)
            features = extract_features(
                ref_a, ref_b, emb_cos,
                gate.cosine_title(bug_a.id, bug_b.id),
                gate.cosine_body(bug_a.id, bug_b.id),
                gate.cosine_traceback(bug_a.id, bug_b.id),
                gate.tfidf_knn_rank(bug_a.id, bug_b.id),
                gate,
            )
            feature_list.append(features)
            labels.append(v.duplicate)

        # Load Launchpad duplicate_of links as high-confidence positive labels
        lp_bugs = list(
            session.exec(
                select(Bug).where(
                    Bug.duplicate_of_source_id.is_not(None),  # type: ignore[arg-type]
                    Bug.source == BugSource.LAUNCHPAD,
                )
            )
        )
        for bug in lp_bugs:
            target = session.exec(
                select(Bug).where(
                    Bug.source == BugSource.LAUNCHPAD,
                    Bug.source_id == bug.duplicate_of_source_id,
                )
            ).first()
            if target is None or target.id == bug.id:
                continue
            ref_a = _bug_to_ref(bug)
            ref_b = _bug_to_ref(target)
            emb_cos = _estimate_embedding_cosine(bug, target)
            features = extract_features(
                ref_a, ref_b, emb_cos,
                gate.cosine_title(bug.id, target.id),
                gate.cosine_body(bug.id, target.id),
                gate.cosine_traceback(bug.id, target.id),
                gate.tfidf_knn_rank(bug.id, target.id),
                gate,
            )
            feature_list.append(features)
            labels.append(True)

        self.sample_count = len(labels)
        min_samples = settings.dedup_classifier_min_samples

        if self.sample_count < min_samples:
            log.info(
                "classifier: %d samples < %d minimum — skipping classifier",
                self.sample_count, min_samples,
            )
            self.model = None
            return self.sample_count

        X = np.array(feature_list)
        y = np.array(labels, dtype=np.float64)

        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        )
        self.model.fit(X, y)

        # Cross-validation metrics
        try:
            scores = cross_val_score(self.model, X, y, cv=min(5, max(2, self.sample_count // 10)), scoring="f1")
            log.info(
                "classifier: trained on %d samples (CV F1: %.3f ± %.3f)",
                self.sample_count, scores.mean(), scores.std(),
            )
        except Exception:
            log.info("classifier: trained on %d samples (CV skipped)", self.sample_count)

        return self.sample_count

    def predict_proba(
        self,
        ref_a: BugRef,
        ref_b: BugRef,
        embedding_cosine: float,
        tfidf_title_cosine: float,
        tfidf_body_cosine: float,
        tfidf_traceback_cosine: float,
        tfidf_knn_rank: int,
        gate: TfidfGate,
    ) -> float:
        """Return P(duplicate). Returns 0.5 if model is None (uncertain)."""
        if self.model is None:
            return 0.5
        features = extract_features(
            ref_a, ref_b, embedding_cosine,
            tfidf_title_cosine, tfidf_body_cosine,
            tfidf_traceback_cosine, tfidf_knn_rank, gate,
        )
        return float(self.model.predict_proba(features.reshape(1, -1))[0, 1])


# ---- Pre-filter main entry point -------------------------------------------


@dataclass(slots=True)
class PrefilterResult:
    candidates: list[CandidatePair]
    auto_accepted: list[VerifiedPair]
    auto_rejected: int
    tfidf_filtered: int
    combined_rejected: int
    classifier_trained: bool
    classifier_samples: int


def _bug_to_ref(bug: Bug) -> BugRef:
    return BugRef(
        id=bug.id,  # type: ignore[arg-type]
        embedding_id=bug.embedding_id or "",
        source=bug.source.value,
        package=bug.package,
        title=bug.title,
        body=bug.body,
        updated_at=bug.updated_at,
        cluster_id=bug.cluster_id,
    )


def _estimate_embedding_cosine(bug_a: Bug, bug_b: Bug) -> float:
    """Rough embedding cosine estimate for training pairs.

    During training we don't have the k-NN scores stored, so we approximate
    using lexical similarity as a proxy. This is only used for training
    feature extraction — inference uses the actual k-NN score.
    """
    return lexical_similarity(
        bug_a.title, bug_b.title, bug_a.body, bug_b.body
    )


def prefilter_candidates(
    candidates: list[CandidatePair],
    bug_by_id: dict[int, Bug],
    settings: Settings,
    session: Session,
    package: str | None = None,
    use_classifier: bool = True,
    package_thresholds: "object | None" = None,
) -> PrefilterResult:
    """Apply TF-IDF gates + combined score floor + optional classifier.

    Args:
        candidates: Raw candidate pairs from ``generate_candidates``.
        bug_by_id: All bugs referenced by candidates.
        settings: Application settings (global defaults).
        session: DB session for classifier training.
        package: Package name (for per-package threshold lookup).
        use_classifier: Whether to train + use the ML classifier.
        package_thresholds: Optional :class:`PackageThresholds` override.
    """
    from blinker.models.package_thresholds import PackageThresholds

    # Resolve effective thresholds
    pt: PackageThresholds | None = package_thresholds
    if pt is not None and package is not None:
        min_tfidf = pt.min_tfidf_similarity
        combined_floor = pt.combined_score_floor
        accept_thresh = pt.accept_threshold
        reject_thresh = pt.reject_threshold
    else:
        min_tfidf = settings.dedup_min_tfidf_similarity
        combined_floor = settings.dedup_combined_score_floor
        accept_thresh = settings.dedup_classifier_accept_threshold
        reject_thresh = settings.dedup_classifier_reject_threshold

    # Build TF-IDF gate from all bugs
    refs = [
        _bug_to_ref(bug_by_id[bid])
        for bid in bug_by_id
        if bug_by_id.get(bid) is not None
    ]
    gate = TfidfGate(refs, top_k=settings.dedup_top_k)

    # Phase 1: TF-IDF gate
    tfidf_filtered = 0
    survivors: list[CandidatePair] = []
    for pair in candidates:
        max_tfidf = gate.max_tfidf(pair.a, pair.b)
        if max_tfidf < min_tfidf:
            tfidf_filtered += 1
            continue
        survivors.append(pair)

    # Phase 2: Combined score floor
    combined_rejected = 0
    floor_survivors: list[CandidatePair] = []
    for pair in survivors:
        max_tfidf = gate.max_tfidf(pair.a, pair.b)
        combined_score = pair.score * max_tfidf
        if combined_score < combined_floor:
            combined_rejected += 1
            continue
        floor_survivors.append(pair)

    # Phase 3: Classifier (if enabled and enough data)
    auto_accepted: list[VerifiedPair] = []
    auto_rejected = 0
    classifier_trained = False
    classifier_samples = 0

    if use_classifier:
        classifier = PairClassifier()
        classifier_samples = classifier.train(session, gate, settings)
        classifier_trained = classifier.model is not None

        if classifier_trained:
            remaining: list[CandidatePair] = []
            for pair in floor_survivors:
                bug_a = bug_by_id.get(pair.a)
                bug_b = bug_by_id.get(pair.b)
                if bug_a is None or bug_b is None:
                    remaining.append(pair)
                    continue
                ref_a = _bug_to_ref(bug_a)
                ref_b = _bug_to_ref(bug_b)
                proba = classifier.predict_proba(
                    ref_a, ref_b, pair.score,
                    gate.cosine_title(pair.a, pair.b),
                    gate.cosine_body(pair.a, pair.b),
                    gate.cosine_traceback(pair.a, pair.b),
                    gate.tfidf_knn_rank(pair.a, pair.b),
                    gate,
                )
                if proba > accept_thresh:
                    auto_accepted.append(
                        VerifiedPair(
                            a=pair.a,
                            b=pair.b,
                            confidence=proba,
                            reason=f"ML classifier P={proba:.2f} (auto-accepted)",
                        )
                    )
                elif proba < reject_thresh:
                    auto_rejected += 1
                else:
                    remaining.append(pair)
            final_candidates = remaining
        else:
            final_candidates = floor_survivors
    else:
        final_candidates = floor_survivors

    return PrefilterResult(
        candidates=final_candidates,
        auto_accepted=auto_accepted,
        auto_rejected=auto_rejected,
        tfidf_filtered=tfidf_filtered,
        combined_rejected=combined_rejected,
        classifier_trained=classifier_trained,
        classifier_samples=classifier_samples,
    )
