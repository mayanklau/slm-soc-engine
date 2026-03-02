"""
RAG Retrieval Engine
====================
Retrieval-Augmented Generation for security log analysis.

Chunking Strategies:
  1. Time Window — Fixed time-window chunks (e.g., 5 min)
  2. Session-Based — Group by source IP session windows
  3. Attack Chain — Correlate by attack progression patterns

Similarity Algorithms:
  - Cosine similarity (default)
  - Dot product
  - Euclidean distance

Ranking:
  - Similarity score (0.4 weight)
  - Threat relevance (0.35 weight)
  - Time proximity (0.25 weight)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import numpy as np
import structlog

from src.normalization import OCSFEvent, OCSFSeverity
from src.storage import StorageManager
from src.utils import metrics

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Chunking Strategies
# ---------------------------------------------------------------------------

@dataclass
class LogChunk:
    """A chunk of related log events for RAG context."""
    chunk_id: str
    events: list[dict]
    strategy: str
    time_start: str = ""
    time_end: str = ""
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.events)

    def to_context_string(self, max_events: int = 50) -> str:
        """Convert chunk to text for SLM context window."""
        lines = [f"[Chunk: {self.strategy} | {self.time_start} → {self.time_end} | {self.size} events]"]
        for event in self.events[:max_events]:
            text = event.get("text", event.get("message", str(event)))
            lines.append(f"  - {text}")
        if self.size > max_events:
            lines.append(f"  ... and {self.size - max_events} more events")
        return "\n".join(lines)


class ChunkingStrategy(ABC):
    """Abstract chunking strategy."""

    @abstractmethod
    def chunk(self, events: list[dict]) -> list[LogChunk]:
        """Group events into chunks."""


class TimeWindowChunker(ChunkingStrategy):
    """Group events by fixed time windows."""

    def __init__(self, window_seconds: int = 300):
        self.window = window_seconds

    def chunk(self, events: list[dict]) -> list[LogChunk]:
        if not events:
            return []

        # Sort by time
        sorted_events = sorted(events, key=lambda e: e.get("metadata", {}).get("time", ""))

        chunks = []
        current_events = []
        window_start = None

        for event in sorted_events:
            event_time = event.get("metadata", {}).get("time", "")

            if window_start is None:
                window_start = event_time
                current_events = [event]
                continue

            # Simple time diff check (simplified for demo)
            if len(current_events) >= 100:  # Max events per chunk
                chunks.append(
                    LogChunk(
                        chunk_id=f"tw-{len(chunks)}",
                        events=current_events,
                        strategy="time_window",
                        time_start=window_start,
                        time_end=event_time,
                    )
                )
                current_events = [event]
                window_start = event_time
            else:
                current_events.append(event)

        # Final chunk
        if current_events:
            chunks.append(
                LogChunk(
                    chunk_id=f"tw-{len(chunks)}",
                    events=current_events,
                    strategy="time_window",
                    time_start=window_start,
                    time_end=current_events[-1].get("metadata", {}).get("time", ""),
                )
            )

        return chunks


class SessionChunker(ChunkingStrategy):
    """Group events by source IP session windows."""

    def __init__(self, session_timeout_seconds: int = 1800):
        self.timeout = session_timeout_seconds

    def chunk(self, events: list[dict]) -> list[LogChunk]:
        # Group by source IP
        sessions: dict[str, list[dict]] = {}
        for event in events:
            src_ip = event.get("metadata", {}).get("src_ip", "unknown")
            if src_ip not in sessions:
                sessions[src_ip] = []
            sessions[src_ip].append(event)

        chunks = []
        for ip, ip_events in sessions.items():
            if ip_events:
                chunks.append(
                    LogChunk(
                        chunk_id=f"session-{ip}-{len(chunks)}",
                        events=ip_events,
                        strategy="session_based",
                        metadata={"source_ip": ip},
                    )
                )

        return chunks


class AttackChainChunker(ChunkingStrategy):
    """Group events by correlated attack progression."""

    ATTACK_INDICATORS = [
        "failed", "denied", "blocked", "malware", "exploit",
        "brute", "scan", "injection", "overflow", "escalat",
        "lateral", "exfiltrat", "c2", "beacon", "reverse shell",
    ]

    def __init__(self, correlation_window_seconds: int = 600):
        self.window = correlation_window_seconds

    def chunk(self, events: list[dict]) -> list[LogChunk]:
        # Filter to suspicious events
        suspicious = []
        for event in events:
            text = event.get("text", event.get("message", "")).lower()
            if any(ind in text for ind in self.ATTACK_INDICATORS):
                suspicious.append(event)

        if not suspicious:
            return []

        # Group correlated suspicious events
        chunks = []
        current = [suspicious[0]]

        for event in suspicious[1:]:
            # Check IP correlation
            curr_ips = {
                e.get("metadata", {}).get("src_ip", "") for e in current
            } | {
                e.get("metadata", {}).get("dst_ip", "") for e in current
            }
            event_ips = {
                event.get("metadata", {}).get("src_ip", ""),
                event.get("metadata", {}).get("dst_ip", ""),
            }

            if curr_ips & event_ips - {""}:
                current.append(event)
            else:
                if len(current) >= 2:  # Only keep chains with 2+ events
                    chunks.append(
                        LogChunk(
                            chunk_id=f"attack-{len(chunks)}",
                            events=current,
                            strategy="attack_chain",
                            metadata={"correlated_ips": list(curr_ips - {""})},
                        )
                    )
                current = [event]

        if len(current) >= 2:
            chunks.append(
                LogChunk(
                    chunk_id=f"attack-{len(chunks)}",
                    events=current,
                    strategy="attack_chain",
                )
            )

        return chunks


# ---------------------------------------------------------------------------
# Similarity & Ranking
# ---------------------------------------------------------------------------

class SimilarityAlgorithm(str, Enum):
    COSINE = "cosine"
    DOT_PRODUCT = "dot_product"
    EUCLIDEAN = "euclidean"


def compute_similarity(
    query_vec: np.ndarray,
    doc_vec: np.ndarray,
    algorithm: SimilarityAlgorithm = SimilarityAlgorithm.COSINE,
) -> float:
    """Compute similarity between two vectors."""
    if algorithm == SimilarityAlgorithm.COSINE:
        norm_q = np.linalg.norm(query_vec)
        norm_d = np.linalg.norm(doc_vec)
        if norm_q == 0 or norm_d == 0:
            return 0.0
        return float(np.dot(query_vec, doc_vec) / (norm_q * norm_d))

    elif algorithm == SimilarityAlgorithm.DOT_PRODUCT:
        return float(np.dot(query_vec, doc_vec))

    elif algorithm == SimilarityAlgorithm.EUCLIDEAN:
        dist = float(np.linalg.norm(query_vec - doc_vec))
        return 1.0 / (1.0 + dist)  # Convert distance to similarity

    return 0.0


@dataclass
class RankedResult:
    """A search result with composite ranking score."""
    event: dict
    similarity_score: float = 0.0
    threat_relevance: float = 0.0
    time_proximity: float = 0.0
    final_score: float = 0.0

    def compute_final_score(
        self,
        w_similarity: float = 0.4,
        w_threat: float = 0.35,
        w_time: float = 0.25,
    ):
        self.final_score = (
            w_similarity * self.similarity_score
            + w_threat * self.threat_relevance
            + w_time * self.time_proximity
        )


class ResultRanker:
    """Rank retrieval results using composite scoring."""

    THREAT_KEYWORDS = {
        "critical": 1.0, "alert": 0.9, "malware": 0.95, "exploit": 0.9,
        "brute": 0.8, "scan": 0.6, "denied": 0.5, "failed": 0.4,
        "lateral": 0.85, "exfiltration": 0.95, "c2": 0.9, "backdoor": 0.9,
        "ransomware": 1.0, "phishing": 0.8, "injection": 0.85,
    }

    def __init__(
        self,
        w_similarity: float = 0.4,
        w_threat: float = 0.35,
        w_time: float = 0.25,
    ):
        self.w_similarity = w_similarity
        self.w_threat = w_threat
        self.w_time = w_time

    def _compute_threat_relevance(self, event: dict) -> float:
        """Score threat relevance based on severity and keywords."""
        score = 0.0

        # Severity contribution
        severity = event.get("metadata", {}).get("severity_id", 1)
        score += min(severity / 6.0, 1.0) * 0.5

        # Keyword contribution
        text = event.get("text", "").lower()
        keyword_scores = [
            v for k, v in self.THREAT_KEYWORDS.items() if k in text
        ]
        if keyword_scores:
            score += max(keyword_scores) * 0.5

        return min(score, 1.0)

    def _compute_time_proximity(self, event: dict, reference_time: str = None) -> float:
        """Score time proximity (more recent = higher score)."""
        event_time = event.get("metadata", {}).get("time", "")
        if not event_time:
            return 0.5  # Neutral if no time

        try:
            et = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            hours_ago = (now - et).total_seconds() / 3600
            # Exponential decay: recent events score higher
            return max(0.0, np.exp(-hours_ago / 24.0))
        except Exception:
            return 0.5

    def rank(self, results: list[dict]) -> list[RankedResult]:
        """Rank a list of retrieval results."""
        ranked = []
        for event in results:
            r = RankedResult(
                event=event,
                similarity_score=event.get("similarity_score", 0.5),
                threat_relevance=self._compute_threat_relevance(event),
                time_proximity=self._compute_time_proximity(event),
            )
            r.compute_final_score(self.w_similarity, self.w_threat, self.w_time)
            ranked.append(r)

        ranked.sort(key=lambda x: x.final_score, reverse=True)
        return ranked


# ---------------------------------------------------------------------------
# RAG Retrieval Engine
# ---------------------------------------------------------------------------

class RAGEngine:
    """
    Full RAG pipeline for security log analysis.
    Retrieves, chunks, ranks, and assembles context for SLM.
    """

    def __init__(
        self,
        storage: StorageManager,
        default_strategy: str = "time_window",
        similarity_algorithm: str = "cosine",
        top_k: int = 20,
        score_threshold: float = 0.65,
    ):
        self.storage = storage
        self.default_strategy = default_strategy
        self.similarity_algo = SimilarityAlgorithm(similarity_algorithm)
        self.top_k = top_k
        self.score_threshold = score_threshold

        # Initialize components
        self.chunkers: dict[str, ChunkingStrategy] = {
            "time_window": TimeWindowChunker(window_seconds=300),
            "session_based": SessionChunker(session_timeout_seconds=1800),
            "attack_chain": AttackChainChunker(correlation_window_seconds=600),
        }
        self.ranker = ResultRanker()

    async def retrieve(
        self,
        query: str,
        strategy: str = None,
        top_k: int = None,
        severity_min: int = 0,
    ) -> list[RankedResult]:
        """
        Full retrieval pipeline:
        1. Semantic search in vector store
        2. Rank results
        3. Filter by threshold
        """
        top_k = top_k or self.top_k
        strategy = strategy or self.default_strategy

        start = time.monotonic()

        # Step 1: Semantic search
        raw_results = await self.storage.semantic_search(
            query=query, limit=top_k * 2, severity_min=severity_min
        )

        # Step 2: Rank
        ranked = self.ranker.rank(raw_results)

        # Step 3: Filter by threshold
        filtered = [
            r for r in ranked if r.final_score >= self.score_threshold
        ][:top_k]

        elapsed = time.monotonic() - start
        metrics.observe("rag.retrieval_time_ms", elapsed * 1000)
        metrics.increment("rag.retrievals")

        logger.info(
            "rag_retrieval_complete",
            query=query[:100],
            raw_results=len(raw_results),
            ranked=len(ranked),
            filtered=len(filtered),
            elapsed_ms=round(elapsed * 1000, 2),
        )

        return filtered

    async def retrieve_and_chunk(
        self,
        query: str,
        strategy: str = None,
        top_k: int = None,
    ) -> list[LogChunk]:
        """Retrieve results and organize into chunks."""
        results = await self.retrieve(query, strategy=strategy, top_k=top_k)
        events = [r.event for r in results]

        strategy = strategy or self.default_strategy
        chunker = self.chunkers.get(strategy, self.chunkers["time_window"])

        return chunker.chunk(events)

    async def build_context(
        self,
        query: str,
        max_context_tokens: int = 2048,
        strategy: str = None,
    ) -> str:
        """
        Build a context string for the SLM from retrieved chunks.
        Respects token budget for SLM context window.
        """
        chunks = await self.retrieve_and_chunk(query, strategy=strategy)

        context_parts = []
        total_chars = 0
        char_budget = max_context_tokens * 4  # Rough chars-to-tokens estimate

        for chunk in chunks:
            chunk_text = chunk.to_context_string(max_events=20)
            if total_chars + len(chunk_text) > char_budget:
                break
            context_parts.append(chunk_text)
            total_chars += len(chunk_text)

        context = "\n\n".join(context_parts)

        logger.info(
            "rag_context_built",
            chunks_used=len(context_parts),
            total_chars=total_chars,
            query=query[:100],
        )

        return context

    async def evaluate_retrieval(
        self,
        query: str,
        ground_truth_ids: list[str],
        top_k: int = None,
    ) -> dict[str, float]:
        """
        Evaluate retrieval quality against ground truth.
        Returns precision, recall, AUC approximation.
        """
        results = await self.retrieve(query, top_k=top_k)
        retrieved_ids = {r.event.get("event_id", "") for r in results}
        truth_set = set(ground_truth_ids)

        tp = len(retrieved_ids & truth_set)
        fp = len(retrieved_ids - truth_set)
        fn = len(truth_set - retrieved_ids)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "mean_score": round(
                np.mean([r.final_score for r in results]) if results else 0.0, 4
            ),
        }
