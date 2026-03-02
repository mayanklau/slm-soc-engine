"""
Storage Layer
=============
Multi-tier storage for normalized security events.

Tier 1 — Redis Cache:
    Hot data, recent events, session state, fast lookups.

Tier 2 — Vector DB (ChromaDB):
    Embedding-indexed events for semantic similarity search (RAG).

Tier 3 — Graph DB (Neo4j):
    Relationship-mapped events for attack chain correlation.

Key Design:
    SLM cannot load all logs into context.
    Storage enables query-specific retrieval instead of full dataset ingestion.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import structlog

from src.normalization import OCSFEvent
from src.utils import metrics

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract Storage Interface
# ---------------------------------------------------------------------------

class EventStore(ABC):
    """Abstract interface for event storage backends."""

    @abstractmethod
    async def store(self, events: list[OCSFEvent]) -> int:
        """Store events, return count stored."""

    @abstractmethod
    async def query(self, query: str, limit: int = 20, **kwargs) -> list[dict]:
        """Query events by text/semantic search."""

    @abstractmethod
    async def get_by_id(self, event_id: str) -> Optional[dict]:
        """Retrieve a single event by ID."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if storage backend is healthy."""


# ---------------------------------------------------------------------------
# Vector Store (ChromaDB)
# ---------------------------------------------------------------------------

class VectorStore(EventStore):
    """
    ChromaDB-backed vector store for semantic search over security events.
    Embeddings generated via sentence-transformers.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        collection_name: str = "soc_logs",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self._client = None
        self._collection = None
        self._embedder = None

    async def initialize(self):
        """Initialize ChromaDB client and embedding model."""
        try:
            import chromadb

            self._client = chromadb.HttpClient(host=self.host, port=self.port)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("vector_store_initialized", collection=self.collection_name)
        except Exception as e:
            logger.warning("chromadb_unavailable, using in-memory fallback", error=str(e))
            import chromadb

            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
            logger.info("embedding_model_loaded", model=self.embedding_model_name)
        except Exception as e:
            logger.warning("embedder_load_failed", error=str(e))

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for text list."""
        if self._embedder is None:
            # Fallback: simple hash-based pseudo-embeddings for dev/testing
            import hashlib

            def pseudo_embed(text):
                h = hashlib.sha256(text.encode()).digest()
                return [float(b) / 255.0 for b in h[:384]]

            return [pseudo_embed(t) for t in texts]

        return self._embedder.encode(texts, show_progress_bar=False).tolist()

    async def store(self, events: list[OCSFEvent]) -> int:
        """Store OCSF events with their embeddings."""
        if not self._collection or not events:
            return 0

        texts = [e.to_embedding_text() for e in events]
        embeddings = self._embed(texts)

        ids = [e.event_id for e in events]
        documents = texts
        metadatas = [
            {
                "severity_id": e.severity_id,
                "src_ip": e.src_ip or "",
                "dst_ip": e.dst_ip or "",
                "actor_user": e.actor_user or "",
                "source_type": e.source_type,
                "time": e.time,
                "category_uid": e.category_uid,
                "mitre_technique": e.mitre_technique or "",
            }
            for e in events
        ]

        try:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            metrics.increment("storage.vector.events_stored", len(events))
            return len(events)
        except Exception as e:
            logger.error("vector_store_error", error=str(e))
            return 0

    async def query(
        self,
        query: str,
        limit: int = 20,
        severity_min: int = 0,
        time_after: str = None,
        **kwargs,
    ) -> list[dict]:
        """Semantic similarity search over stored events."""
        if not self._collection:
            return []

        query_embedding = self._embed([query])[0]

        where_filter = {}
        if severity_min > 0:
            where_filter["severity_id"] = {"$gte": severity_min}

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where=where_filter if where_filter else None,
                include=["documents", "metadatas", "distances"],
            )

            events = []
            for i in range(len(results["ids"][0])):
                events.append(
                    {
                        "event_id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "similarity_score": 1.0 - results["distances"][0][i],
                    }
                )

            metrics.increment("storage.vector.queries")
            return events
        except Exception as e:
            logger.error("vector_query_error", error=str(e))
            return []

    async def get_by_id(self, event_id: str) -> Optional[dict]:
        if not self._collection:
            return None
        try:
            result = self._collection.get(ids=[event_id], include=["documents", "metadatas"])
            if result["ids"]:
                return {
                    "event_id": result["ids"][0],
                    "text": result["documents"][0],
                    "metadata": result["metadatas"][0],
                }
        except Exception:
            pass
        return None

    async def health_check(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Graph Store (Neo4j)
# ---------------------------------------------------------------------------

class GraphStore(EventStore):
    """
    Neo4j-backed graph store for attack chain correlation.
    Maps relationships: IP→Event, User→Event, Attack→Technique, etc.
    """

    def __init__(self, uri: str = "bolt://localhost:7687", user: str = "neo4j", password: str = "changeme"):
        self.uri = uri
        self.user = user
        self.password = password
        self._driver = None

    async def initialize(self):
        try:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Create constraints/indexes
            with self._driver.session() as session:
                session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Event) REQUIRE e.event_id IS UNIQUE")
                session.run("CREATE INDEX IF NOT EXISTS FOR (i:IP) ON (i.address)")
                session.run("CREATE INDEX IF NOT EXISTS FOR (u:User) ON (u.name)")
            logger.info("graph_store_initialized")
        except Exception as e:
            logger.warning("neo4j_unavailable", error=str(e))

    async def store(self, events: list[OCSFEvent]) -> int:
        """Store events as graph nodes with relationships."""
        if not self._driver:
            return 0

        count = 0
        with self._driver.session() as session:
            for event in events:
                try:
                    # Create event node
                    session.run(
                        """
                        MERGE (e:Event {event_id: $event_id})
                        SET e.message = $message,
                            e.severity_id = $severity_id,
                            e.time = $time,
                            e.category_uid = $category_uid
                        """,
                        event_id=event.event_id,
                        message=event.message[:500],
                        severity_id=event.severity_id,
                        time=event.time,
                        category_uid=event.category_uid,
                    )

                    # Create IP relationships
                    if event.src_ip:
                        session.run(
                            """
                            MERGE (ip:IP {address: $ip})
                            WITH ip
                            MATCH (e:Event {event_id: $event_id})
                            MERGE (ip)-[:SOURCE_OF]->(e)
                            """,
                            ip=event.src_ip, event_id=event.event_id,
                        )
                    if event.dst_ip:
                        session.run(
                            """
                            MERGE (ip:IP {address: $ip})
                            WITH ip
                            MATCH (e:Event {event_id: $event_id})
                            MERGE (e)-[:TARGETS]->(ip)
                            """,
                            ip=event.dst_ip, event_id=event.event_id,
                        )

                    # Create user relationships
                    if event.actor_user:
                        session.run(
                            """
                            MERGE (u:User {name: $user})
                            WITH u
                            MATCH (e:Event {event_id: $event_id})
                            MERGE (u)-[:PERFORMED]->(e)
                            """,
                            user=event.actor_user, event_id=event.event_id,
                        )

                    # Create MITRE ATT&CK relationships
                    if event.mitre_technique:
                        session.run(
                            """
                            MERGE (t:Technique {id: $technique})
                            WITH t
                            MATCH (e:Event {event_id: $event_id})
                            MERGE (e)-[:USES_TECHNIQUE]->(t)
                            """,
                            technique=event.mitre_technique, event_id=event.event_id,
                        )

                    count += 1
                except Exception as e:
                    logger.error("graph_store_event_error", error=str(e))

        metrics.increment("storage.graph.events_stored", count)
        return count

    async def query(self, query: str, limit: int = 20, **kwargs) -> list[dict]:
        """Cypher-based graph traversal query."""
        if not self._driver:
            return []

        try:
            with self._driver.session() as session:
                result = session.run(
                    """
                    MATCH (e:Event)
                    WHERE e.message CONTAINS $query
                    RETURN e
                    ORDER BY e.time DESC
                    LIMIT $limit
                    """,
                    query=query, limit=limit,
                )
                return [dict(record["e"]) for record in result]
        except Exception as e:
            logger.error("graph_query_error", error=str(e))
            return []

    async def find_attack_chain(self, ip: str, time_window_hours: int = 24) -> list[dict]:
        """Traverse graph to find attack chain from a given IP."""
        if not self._driver:
            return []

        try:
            with self._driver.session() as session:
                result = session.run(
                    """
                    MATCH (src:IP {address: $ip})-[:SOURCE_OF]->(e:Event)
                    OPTIONAL MATCH (e)-[:TARGETS]->(dst:IP)
                    OPTIONAL MATCH (e)-[:USES_TECHNIQUE]->(t:Technique)
                    OPTIONAL MATCH (u:User)-[:PERFORMED]->(e)
                    RETURN e, dst, t, u
                    ORDER BY e.time DESC
                    LIMIT 100
                    """,
                    ip=ip,
                )
                chain = []
                for record in result:
                    chain.append({
                        "event": dict(record["e"]) if record["e"] else None,
                        "dst_ip": record["dst"]["address"] if record["dst"] else None,
                        "technique": record["t"]["id"] if record["t"] else None,
                        "user": record["u"]["name"] if record["u"] else None,
                    })
                return chain
        except Exception as e:
            logger.error("attack_chain_query_error", error=str(e))
            return []

    async def get_by_id(self, event_id: str) -> Optional[dict]:
        if not self._driver:
            return None
        try:
            with self._driver.session() as session:
                result = session.run(
                    "MATCH (e:Event {event_id: $id}) RETURN e", id=event_id
                )
                record = result.single()
                return dict(record["e"]) if record else None
        except Exception:
            return None

    async def health_check(self) -> bool:
        try:
            with self._driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Cache Store (Redis)
# ---------------------------------------------------------------------------

class CacheStore(EventStore):
    """
    Redis-backed cache for hot data and session state.
    Fast read/write for recent events and active investigations.
    """

    def __init__(self, url: str = "redis://localhost:6379", ttl_seconds: int = 3600):
        self.url = url
        self.ttl = ttl_seconds
        self._client = None

    async def initialize(self):
        try:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(self.url, decode_responses=True)
            await self._client.ping()
            logger.info("cache_store_initialized")
        except Exception as e:
            logger.warning("redis_unavailable", error=str(e))

    async def store(self, events: list[OCSFEvent]) -> int:
        """Cache events with TTL."""
        if not self._client:
            return 0

        count = 0
        pipe = self._client.pipeline()
        for event in events:
            key = f"event:{event.event_id}"
            pipe.setex(key, self.ttl, json.dumps(event.to_dict()))

            # Index by source IP for fast lookup
            if event.src_ip:
                pipe.lpush(f"ip:{event.src_ip}:events", event.event_id)
                pipe.ltrim(f"ip:{event.src_ip}:events", 0, 999)
                pipe.expire(f"ip:{event.src_ip}:events", self.ttl)

            # Index by user
            if event.actor_user:
                pipe.lpush(f"user:{event.actor_user}:events", event.event_id)
                pipe.ltrim(f"user:{event.actor_user}:events", 0, 999)
                pipe.expire(f"user:{event.actor_user}:events", self.ttl)

            count += 1

        try:
            await pipe.execute()
            metrics.increment("storage.cache.events_stored", count)
            return count
        except Exception as e:
            logger.error("cache_store_error", error=str(e))
            return 0

    async def query(self, query: str, limit: int = 20, **kwargs) -> list[dict]:
        """Query cache by IP or user key patterns."""
        if not self._client:
            return []

        results = []
        # Try IP lookup
        event_ids = await self._client.lrange(f"ip:{query}:events", 0, limit - 1)
        if not event_ids:
            event_ids = await self._client.lrange(f"user:{query}:events", 0, limit - 1)

        for eid in event_ids:
            data = await self._client.get(f"event:{eid}")
            if data:
                results.append(json.loads(data))

        return results

    async def get_by_id(self, event_id: str) -> Optional[dict]:
        if not self._client:
            return None
        data = await self._client.get(f"event:{event_id}")
        return json.loads(data) if data else None

    async def get_recent_by_ip(self, ip: str, limit: int = 50) -> list[dict]:
        """Get recent events for an IP from cache."""
        return await self.query(ip, limit=limit)

    async def health_check(self) -> bool:
        try:
            return await self._client.ping()
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Unified Storage Manager
# ---------------------------------------------------------------------------

class StorageManager:
    """
    Unified interface that coordinates writes across all storage tiers
    and routes queries to the most appropriate backend.
    """

    def __init__(
        self,
        vector_store: VectorStore = None,
        graph_store: GraphStore = None,
        cache_store: CacheStore = None,
    ):
        self.vector = vector_store or VectorStore()
        self.graph = graph_store or GraphStore()
        self.cache = cache_store or CacheStore()

    async def initialize(self):
        """Initialize all storage backends."""
        await self.vector.initialize()
        await self.graph.initialize()
        await self.cache.initialize()
        logger.info("storage_manager_initialized")

    async def store_events(self, events: list[OCSFEvent]) -> dict[str, int]:
        """Store events across all tiers."""
        results = {
            "vector": await self.vector.store(events),
            "graph": await self.graph.store(events),
            "cache": await self.cache.store(events),
        }
        metrics.increment("storage.total_events_stored", len(events))
        return results

    async def semantic_search(self, query: str, limit: int = 20, **kwargs) -> list[dict]:
        """Semantic similarity search via vector store."""
        return await self.vector.query(query, limit=limit, **kwargs)

    async def graph_search(self, query: str, limit: int = 20) -> list[dict]:
        """Graph traversal search."""
        return await self.graph.query(query, limit=limit)

    async def cache_lookup(self, key: str, limit: int = 50) -> list[dict]:
        """Fast cache lookup by IP/user."""
        return await self.cache.query(key, limit=limit)

    async def find_attack_chain(self, ip: str) -> list[dict]:
        """Correlate attack chain via graph store."""
        return await self.graph.find_attack_chain(ip)

    async def health(self) -> dict[str, bool]:
        return {
            "vector": await self.vector.health_check(),
            "graph": await self.graph.health_check(),
            "cache": await self.cache.health_check(),
        }
