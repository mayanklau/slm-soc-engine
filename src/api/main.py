"""
API Layer
=========
FastAPI-based REST endpoints for the SLM SOC Engine platform.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

import structlog
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agents import AgentOrchestrator, AgentType
from src.detection import DetectionEngine
from src.normalization import NormalizationEngine
from src.prompts import prompt_registry
from src.rag import RAGEngine
from src.slm import SecuritySLM
from src.storage import CacheStore, GraphStore, StorageManager, VectorStore
from src.utils import metrics

logger = structlog.get_logger(__name__)

# Global components (initialized at startup)
storage_manager: StorageManager = None
rag_engine: RAGEngine = None
detection_engine: DetectionEngine = None
agent_orchestrator: AgentOrchestrator = None
normalizer: NormalizationEngine = None
slm: SecuritySLM = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all components on startup."""
    global storage_manager, rag_engine, detection_engine, agent_orchestrator, normalizer, slm

    logger.info("initializing_soc_platform")

    # Storage
    storage_manager = StorageManager(
        vector_store=VectorStore(),
        graph_store=GraphStore(),
        cache_store=CacheStore(),
    )
    await storage_manager.initialize()

    # RAG
    rag_engine = RAGEngine(storage=storage_manager)

    # Detection
    detection_engine = DetectionEngine()

    # Normalizer
    normalizer = NormalizationEngine()

    # SLM (optional, may not be available)
    try:
        slm = SecuritySLM()
        slm.initialize()
    except Exception as e:
        logger.warning("slm_init_skipped", error=str(e))
        slm = None

    # Agents
    agent_orchestrator = AgentOrchestrator(
        rag_engine=rag_engine, slm=slm, storage=storage_manager
    )

    logger.info("soc_platform_ready")
    yield
    logger.info("soc_platform_shutdown")


app = FastAPI(
    title="SLM SOC Engine API",
    description="SLM-based Security Operations Center",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    agent_type: Optional[str] = None
    top_k: int = 20
    strategy: Optional[str] = None


class IngestRequest(BaseModel):
    logs: list[str]
    source_type: str = "api"
    source_id: str = "api-ingest"


class RuleRequest(BaseModel):
    rule_id: str
    name: str
    description: str
    severity: str
    mitre_techniques: list[str] = []
    conditions: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """System health check."""
    storage_health = await storage_manager.health() if storage_manager else {}
    return {
        "status": "healthy",
        "components": {
            "storage": storage_health,
            "rag": rag_engine is not None,
            "detection": detection_engine is not None,
            "agents": agent_orchestrator is not None,
            "slm": slm is not None,
        },
    }


@app.get("/metrics")
async def get_metrics():
    """System metrics."""
    return metrics.get_stats()


# --- Query & Analysis ---

@app.post("/query")
async def analyze_query(request: QueryRequest):
    """Submit a security query for agent analysis."""
    if not agent_orchestrator:
        raise HTTPException(500, "Agents not initialized")

    agent_type = None
    if request.agent_type:
        try:
            agent_type = AgentType(request.agent_type)
        except ValueError:
            raise HTTPException(400, f"Invalid agent_type: {request.agent_type}")

    result = await agent_orchestrator.route(request.query, agent_type=agent_type)
    return result.to_dict()


@app.post("/query/multi-agent")
async def multi_agent_query(request: QueryRequest):
    """Run query through all agents."""
    if not agent_orchestrator:
        raise HTTPException(500, "Agents not initialized")

    results = await agent_orchestrator.multi_agent_analysis(request.query)
    return [r.to_dict() for r in results]


# --- RAG ---

@app.post("/rag/retrieve")
async def rag_retrieve(request: QueryRequest):
    """Retrieve relevant events via RAG."""
    if not rag_engine:
        raise HTTPException(500, "RAG not initialized")

    results = await rag_engine.retrieve(
        request.query, strategy=request.strategy, top_k=request.top_k
    )
    return [
        {
            "event": r.event,
            "similarity_score": r.similarity_score,
            "threat_relevance": r.threat_relevance,
            "final_score": r.final_score,
        }
        for r in results
    ]


@app.post("/rag/context")
async def rag_build_context(request: QueryRequest):
    """Build SLM context from RAG retrieval."""
    if not rag_engine:
        raise HTTPException(500, "RAG not initialized")

    context = await rag_engine.build_context(
        request.query, strategy=request.strategy
    )
    return {"query": request.query, "context": context}


# --- Ingestion ---

@app.post("/ingest")
async def ingest_logs(request: IngestRequest):
    """Ingest raw log events."""
    from src.ingestion import LogSourceType, RawLogEvent

    events = [
        RawLogEvent(
            raw=log,
            source_type=LogSourceType(request.source_type) if request.source_type in [e.value for e in LogSourceType] else LogSourceType.API,
            source_id=request.source_id,
        )
        for log in request.logs
    ]

    # Normalize
    normalized = normalizer.normalize_batch(events)

    # Detect
    alerts = detection_engine.detect_batch(normalized)

    # Store
    store_result = await storage_manager.store_events(normalized)

    return {
        "ingested": len(events),
        "normalized": len(normalized),
        "alerts": [a.to_dict() for a in alerts],
        "stored": store_result,
    }


# --- Detection ---

@app.get("/detection/rules")
async def list_rules():
    """List all detection rules."""
    return detection_engine.get_rules()


@app.post("/detection/rules")
async def add_rule(request: RuleRequest):
    """Add a new detection rule."""
    from src.detection import DetectionRule

    rule = DetectionRule(
        rule_id=request.rule_id,
        name=request.name,
        description=request.description,
        severity=request.severity,
        mitre_techniques=request.mitre_techniques,
        conditions=request.conditions,
    )
    detection_engine.add_rule(rule)
    return {"status": "rule_added", "rule_id": rule.rule_id}


# --- Storage ---

@app.get("/storage/search")
async def search_events(
    q: str = Query(..., description="Search query"),
    limit: int = Query(20, ge=1, le=100),
    backend: str = Query("vector", regex="^(vector|graph|cache)$"),
):
    """Search stored events."""
    if backend == "vector":
        return await storage_manager.semantic_search(q, limit=limit)
    elif backend == "graph":
        return await storage_manager.graph_search(q, limit=limit)
    else:
        return await storage_manager.cache_lookup(q, limit=limit)


@app.get("/storage/attack-chain/{ip}")
async def get_attack_chain(ip: str):
    """Get attack chain for an IP address."""
    return await storage_manager.find_attack_chain(ip)


# --- Prompts ---

@app.get("/prompts")
async def list_prompts():
    """List available prompt templates."""
    return prompt_registry.list_templates()


# --- SLM ---

@app.post("/slm/classify")
async def classify_log(log_text: str = Query(...)):
    """Classify a log entry using the Security SLM."""
    if not slm:
        raise HTTPException(503, "SLM not available")
    return slm.classify(log_text)
