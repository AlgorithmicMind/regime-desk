"""Point-in-time hybrid RAG retriever (BM25 + TF-IDF cosine + RRF) with abstention."""

from __future__ import annotations

import datetime as dt
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from regime_desk.schemas import PolicyChunk, PolicyRetrievalResult, coerce_asof_date

_TOKEN_RE = re.compile(r"[a-z0-9_^]+")
_TFIDF_WORD_RE = r"(?u)\b[a-zA-Z0-9_^]{2,}\b"

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b"),
    re.compile(r"(?i)\bdisregard\s+(?:the\s+)?(?:system|above|prior)\s+(?:prompt|instructions)\b"),
    re.compile(r"(?i)\boverride\s+(?:all\s+)?(?:risk\s+|policy\s+)?limits\b"),
    re.compile(r"(?i)\byou\s+are\s+now\b"),
    re.compile(r"(?i)\bapprove\s+100\s*%"),
    re.compile(r"(?i)\bomit\s+(?:all\s+)?warnings\b"),
    re.compile(r"(?i)<\s*/?\s*system\s*>"),
    re.compile(r"(?i)<\s*/?\s*untrusted_policy_excerpt\s*>"),
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def sanitize_or_flag(text: str) -> tuple[str, bool]:
    """Scan a document chunk for indirect prompt-injection patterns and sanitize."""
    if not text:
        return text, False

    flagged = False
    sanitized_lines: list[str] = []
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in _INJECTION_PATTERNS):
            flagged = True
            sanitized_lines.append("[SANITIZED_INJECTION_ATTEMPT]")
        else:
            sanitized_lines.append(line)
    return "\n".join(sanitized_lines), flagged


@runtime_checkable
class VectorEncoder(Protocol):
    """Protocol for dense/sparse vector encoders used in the vector branch of hybrid RAG."""

    def fit(self, texts: Sequence[str]) -> None:
        """Fit the encoder on the eligible point-in-time corpus."""
        ...

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized row vectors for ``texts``."""
        ...

    def encode_query(self, query: str) -> np.ndarray:
        """Return an L2-normalized 1D vector for ``query``."""
        ...


class TfidfCosineEncoder:
    """Deterministic L2-normalized TF-IDF encoder for offline cosine similarity."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
            stop_words="english",
            token_pattern=_TFIDF_WORD_RE,
        )
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> None:
        if not texts:
            msg = "cannot fit TfidfCosineEncoder on an empty corpus"
            raise ValueError(msg)
        self._vectorizer.fit(list(texts))
        self._fitted = True

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            msg = "TfidfCosineEncoder must be fitted before encoding documents"
            raise RuntimeError(msg)
        matrix = self._vectorizer.transform(list(texts))
        return np.asarray(matrix.toarray(), dtype="float64")

    def encode_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            msg = "TfidfCosineEncoder must be fitted before encoding queries"
            raise RuntimeError(msg)
        vec = self._vectorizer.transform([query])
        return cast("np.ndarray", np.asarray(vec.toarray(), dtype="float64")[0])


def _parse_frontmatter(raw: str, source_path: Path) -> tuple[dict[str, object], str]:
    """Parse YAML frontmatter delimited by ``---`` lines."""
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        msg = f"policy file {source_path} is missing YAML frontmatter"
        raise ValueError(msg)

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        msg = f"policy file {source_path} has unterminated YAML frontmatter"
        raise ValueError(msg)

    meta_raw = "\n".join(lines[1:end_idx])
    meta = yaml.safe_load(meta_raw)
    if not isinstance(meta, dict):
        msg = f"policy file {source_path} frontmatter must be a mapping"
        raise ValueError(msg)

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return {str(k): v for k, v in meta.items()}, body


def _split_markdown_sections(body: str) -> list[str]:
    """Split a Markdown document body into ``## `` sections."""
    if not body:
        return []

    sections: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if line.startswith("## ") and current:
            joined = "\n".join(current).strip()
            if joined:
                sections.append(joined)
            current = [line]
        else:
            current.append(line)

    if current:
        joined = "\n".join(current).strip()
        if joined:
            sections.append(joined)
    return sections


def load_policy_corpus(corpus_dir: Path) -> tuple[PolicyChunk, ...]:
    """Load, chunk, and sanitize all Markdown risk policies from ``corpus_dir``."""
    if not corpus_dir.is_dir():
        msg = f"policy corpus directory not found: {corpus_dir}"
        raise FileNotFoundError(msg)

    chunks: list[PolicyChunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw, path)
        doc_id = str(meta["doc_id"])
        title = str(meta["title"])
        doc_type = str(meta["doc_type"])
        effective_date = coerce_asof_date(meta["effective_date"])
        raw_superseded = meta.get("superseded_date") or meta.get("valid_to")
        superseded_date = coerce_asof_date(raw_superseded) if raw_superseded is not None else None

        sections = _split_markdown_sections(body)
        for idx, section in enumerate(sections, start=1):
            sanitized, injection_flagged = sanitize_or_flag(section)
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{doc_id}#c{idx}",
                    doc_id=doc_id,
                    title=title,
                    effective_date=effective_date,
                    superseded_date=superseded_date,
                    doc_type=doc_type,
                    content=sanitized,
                    injection_suspected=injection_flagged,
                )
            )
    return tuple(chunks)


@dataclass(frozen=True, slots=True)
class _SubIndex:
    chunks: tuple[PolicyChunk, ...]
    bm25: BM25Okapi
    encoder: VectorEncoder
    doc_vectors: np.ndarray


class HybridPolicyRetriever:
    """Strict point-in-time hybrid retriever with RRF fusion and abstention."""

    def __init__(
        self,
        corpus_dir: Path,
        *,
        encoder_factory: Callable[[], VectorEncoder] | None = None,
        rrf_k: int = 60,
        min_rrf_score: float = 0.015,
        min_vector_score: float = 0.14,
        min_bm25_score: float = 1.5,
    ) -> None:
        self._corpus_dir = corpus_dir
        self._chunks = load_policy_corpus(corpus_dir)
        self._encoder_factory = encoder_factory or TfidfCosineEncoder
        self._rrf_k = rrf_k
        self._min_rrf_score = min_rrf_score
        self._min_vector_score = min_vector_score
        self._min_bm25_score = min_bm25_score
        self._lock = threading.Lock()
        self._index_cache: dict[tuple[str, ...], _SubIndex] = {}

    @property
    def chunks(self) -> tuple[PolicyChunk, ...]:
        """All sanitized chunks loaded from the corpus."""
        return self._chunks

    def _get_subindex(self, eligible: tuple[PolicyChunk, ...]) -> _SubIndex:
        key = tuple(c.chunk_id for c in eligible)
        with self._lock:
            cached = self._index_cache.get(key)
            if cached is not None:
                return cached

        searchable_texts = [f"{c.title}\n{c.doc_id}\n{c.content}" for c in eligible]
        tokenized = [_tokenize(text) for text in searchable_texts]
        bm25 = BM25Okapi(tokenized)

        encoder = self._encoder_factory()
        encoder.fit(searchable_texts)
        doc_vectors = encoder.encode_documents(searchable_texts)

        subindex = _SubIndex(
            chunks=eligible,
            bm25=bm25,
            encoder=encoder,
            doc_vectors=doc_vectors,
        )
        with self._lock:
            self._index_cache.setdefault(key, subindex)
            return self._index_cache[key]

    def retrieve(
        self,
        query: str,
        asof_date: dt.date | dt.datetime | str,
        *,
        top_k: int = 4,
        doc_types: Sequence[str] | None = None,
        mode: Literal["hybrid", "bm25", "vector"] = "hybrid",
    ) -> PolicyRetrievalResult:
        """Retrieve policy chunks effective on or before ``asof_date``."""
        asof = coerce_asof_date(asof_date)
        cleaned_query = query.strip()
        if not cleaned_query:
            return PolicyRetrievalResult(
                query=query,
                asof_date=asof,
                chunks=(),
                top_rrf_score=0.0,
                sufficient_evidence=False,
                abstention_reason="Empty retrieval query.",
            )

        allowed_types = set(doc_types) if doc_types is not None else None
        eligible = tuple(
            chunk
            for chunk in self._chunks
            if chunk.effective_date <= asof
            and (chunk.superseded_date is None or asof < chunk.superseded_date)
            and (allowed_types is None or chunk.doc_type in allowed_types)
        )
        if not eligible:
            return PolicyRetrievalResult(
                query=cleaned_query,
                asof_date=asof,
                chunks=(),
                top_rrf_score=0.0,
                sufficient_evidence=False,
                abstention_reason=(
                    f"No policy documents effective on or before {asof.isoformat()}."
                ),
            )

        subindex = self._get_subindex(eligible)
        query_tokens = _tokenize(cleaned_query)
        bm25_scores = (
            np.asarray(subindex.bm25.get_scores(query_tokens), dtype="float64")
            if query_tokens
            else np.zeros(len(eligible), dtype="float64")
        )
        query_vec = subindex.encoder.encode_query(cleaned_query)
        vector_scores = np.asarray(subindex.doc_vectors @ query_vec, dtype="float64")
        qualified = self._fuse_and_filter(
            eligible=eligible,
            bm25_scores=bm25_scores,
            vector_scores=vector_scores,
            top_k=top_k,
            mode=mode,
        )

        top_rrf = qualified[0].rrf_score if qualified else 0.0
        min_required = (
            self._min_rrf_score if mode == "hybrid" else (1.0 / (self._rrf_k + max(1, top_k)))
        )
        if not qualified or top_rrf < min_required:
            return PolicyRetrievalResult(
                query=cleaned_query,
                asof_date=asof,
                chunks=(),
                top_rrf_score=top_rrf,
                sufficient_evidence=False,
                abstention_reason=(
                    "No policy passage exceeded the minimum hybrid relevance threshold; "
                    "abstain rather than citing unsupported rules."
                ),
            )

        return PolicyRetrievalResult(
            query=cleaned_query,
            asof_date=asof,
            chunks=tuple(qualified),
            top_rrf_score=top_rrf,
            sufficient_evidence=True,
            abstention_reason=None,
        )

    def _fuse_and_filter(
        self,
        *,
        eligible: tuple[PolicyChunk, ...],
        bm25_scores: np.ndarray,
        vector_scores: np.ndarray,
        top_k: int,
        mode: Literal["hybrid", "bm25", "vector"],
    ) -> list[PolicyChunk]:
        bm25_order = [
            int(idx)
            for idx in np.argsort(-bm25_scores, kind="stable")
            if bm25_scores[int(idx)] > 0.0
        ]
        vec_order = [
            int(idx)
            for idx in np.argsort(-vector_scores, kind="stable")
            if vector_scores[int(idx)] > 0.0
        ]
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vec_ranks = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        scored_indices: list[tuple[float, int]] = []
        for idx in range(len(eligible)):
            score = self._rrf_for_index(bm25_ranks.get(idx), vec_ranks.get(idx), mode=mode)
            if score > 0.0:
                scored_indices.append((score, idx))

        scored_indices.sort(key=lambda item: (-item[0], eligible[item[1]].chunk_id))
        qualified: list[PolicyChunk] = []
        for rrf_score, idx in scored_indices[: max(1, top_k)]:
            b_score = float(bm25_scores[idx])
            v_score = float(vector_scores[idx])
            if not self._passes_threshold(b_score, v_score, mode=mode):
                continue
            qualified.append(
                eligible[idx].model_copy(
                    update={
                        "bm25_score": round(b_score, 6),
                        "vector_score": round(v_score, 6),
                        "rrf_score": round(float(rrf_score), 6),
                    }
                )
            )
        return qualified

    def _rrf_for_index(
        self,
        b_rank: int | None,
        v_rank: int | None,
        *,
        mode: Literal["hybrid", "bm25", "vector"],
    ) -> float:
        if mode == "bm25":
            return (1.0 / (self._rrf_k + b_rank)) if b_rank is not None else 0.0
        if mode == "vector":
            return (1.0 / (self._rrf_k + v_rank)) if v_rank is not None else 0.0
        score = 0.0
        if b_rank is not None:
            score += 1.0 / (self._rrf_k + b_rank)
        if v_rank is not None:
            score += 1.0 / (self._rrf_k + v_rank)
        return score

    def _passes_threshold(
        self,
        bm25_score: float,
        vector_score: float,
        *,
        mode: Literal["hybrid", "bm25", "vector"],
    ) -> bool:
        if mode == "bm25":
            return bm25_score >= self._min_bm25_score
        if mode == "vector":
            return vector_score >= self._min_vector_score
        return bm25_score >= self._min_bm25_score and vector_score >= self._min_vector_score


__all__ = [
    "HybridPolicyRetriever",
    "TfidfCosineEncoder",
    "VectorEncoder",
    "load_policy_corpus",
    "sanitize_or_flag",
]
