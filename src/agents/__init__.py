"""
Agent Toolchain
===============
Specialized sub-agents for SOC operations using ReAct reasoning.

Agents:
  1. Triage Agent — Initial alert classification and prioritization
  2. Threat Hunter Agent — Proactive threat hunting across log corpus
  3. Forensics Agent — Deep-dive investigation with ReAct reasoning
  4. Detection Agent — Rule-based + anomaly detection engine

Workflow:
  1. User query / alert received
  2. Query triggers specific sub-agents
  3. Sub-agents analyze logs via RAG retrieval
  4. System identifies: anomalies, novel patterns, repeated attack signatures
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import structlog

from src.rag import RAGEngine, RankedResult
from src.slm import SecuritySLM
from src.storage import StorageManager
from src.utils import generate_event_id, metrics, timestamp_now

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Agent Data Models
# ---------------------------------------------------------------------------

class AgentType(str, Enum):
    TRIAGE = "triage"
    THREAT_HUNTER = "threat_hunter"
    FORENSICS = "forensics"
    DETECTION = "detection"


class ActionType(str, Enum):
    SEARCH = "search"
    CLASSIFY = "classify"
    CORRELATE = "correlate"
    ENRICH = "enrich"
    GRAPH_QUERY = "graph_query"
    CACHE_LOOKUP = "cache_lookup"
    CONCLUDE = "conclude"


@dataclass
class AgentAction:
    """A single action taken by an agent during reasoning."""
    action_type: ActionType
    input_data: str
    output_data: Any = None
    reasoning: str = ""
    timestamp: str = field(default_factory=timestamp_now)


@dataclass
class AgentResult:
    """Final result from agent analysis."""
    agent_type: AgentType
    query: str
    verdict: str = "unknown"
    confidence: float = 0.0
    severity: str = "info"
    summary: str = ""
    actions: list[AgentAction] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    mitre_mappings: list[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    result_id: str = field(default_factory=generate_event_id)

    def to_dict(self) -> dict:
        return {
            "result_id": self.result_id,
            "agent_type": self.agent_type.value,
            "query": self.query,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "severity": self.severity,
            "summary": self.summary,
            "findings": self.findings,
            "recommendations": self.recommendations,
            "mitre_mappings": self.mitre_mappings,
            "actions_taken": len(self.actions),
            "execution_time_ms": self.execution_time_ms,
        }


# ---------------------------------------------------------------------------
# Base Agent with ReAct Reasoning
# ---------------------------------------------------------------------------

class BaseAgent(ABC):
    """
    Base agent with ReAct (Reason + Act) loop.

    ReAct Pattern:
      Thought → Action → Observation → Thought → ... → Conclusion
    """

    def __init__(
        self,
        agent_type: AgentType,
        rag_engine: RAGEngine,
        slm: SecuritySLM = None,
        storage: StorageManager = None,
        max_iterations: int = 8,
        confidence_threshold: float = 0.7,
    ):
        self.agent_type = agent_type
        self.rag = rag_engine
        self.slm = slm
        self.storage = storage
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold

    @abstractmethod
    async def plan(self, query: str) -> list[AgentAction]:
        """Plan a sequence of actions based on the query."""

    @abstractmethod
    async def reason(self, query: str, actions: list[AgentAction]) -> AgentResult:
        """Synthesize actions into a final result."""

    async def execute_action(self, action: AgentAction) -> AgentAction:
        """Execute a single action using available tools."""
        start = time.monotonic()

        try:
            if action.action_type == ActionType.SEARCH:
                results = await self.rag.retrieve(action.input_data)
                action.output_data = [r.event for r in results]
                action.reasoning = f"Retrieved {len(results)} relevant events"

            elif action.action_type == ActionType.CLASSIFY:
                if self.slm:
                    classification = self.slm.classify(action.input_data)
                    action.output_data = classification
                    action.reasoning = f"Classified as {classification.get('predicted', 'unknown')}"
                else:
                    action.output_data = {"predicted": "unknown", "confidence": 0.0}
                    action.reasoning = "SLM not available for classification"

            elif action.action_type == ActionType.CORRELATE:
                if self.storage:
                    chain = await self.storage.find_attack_chain(action.input_data)
                    action.output_data = chain
                    action.reasoning = f"Found {len(chain)} correlated events"

            elif action.action_type == ActionType.CACHE_LOOKUP:
                if self.storage:
                    cached = await self.storage.cache_lookup(action.input_data)
                    action.output_data = cached
                    action.reasoning = f"Found {len(cached)} cached events"

            elif action.action_type == ActionType.GRAPH_QUERY:
                if self.storage:
                    graph_results = await self.storage.graph_search(action.input_data)
                    action.output_data = graph_results
                    action.reasoning = f"Graph query returned {len(graph_results)} nodes"

        except Exception as e:
            action.output_data = {"error": str(e)}
            action.reasoning = f"Action failed: {str(e)}"
            logger.error("agent_action_error", action=action.action_type.value, error=str(e))

        elapsed = time.monotonic() - start
        metrics.observe(f"agent.{self.agent_type.value}.action_ms", elapsed * 1000)
        return action

    async def run(self, query: str) -> AgentResult:
        """Execute the full ReAct loop."""
        start = time.monotonic()

        # Plan
        actions = await self.plan(query)

        # Execute actions
        executed = []
        for i, action in enumerate(actions[:self.max_iterations]):
            executed_action = await self.execute_action(action)
            executed.append(executed_action)
            logger.debug(
                "agent_action_executed",
                agent=self.agent_type.value,
                step=i + 1,
                action=action.action_type.value,
            )

        # Reason and conclude
        result = await self.reason(query, executed)
        result.execution_time_ms = round((time.monotonic() - start) * 1000, 2)

        metrics.increment(f"agent.{self.agent_type.value}.runs")
        metrics.observe(f"agent.{self.agent_type.value}.total_ms", result.execution_time_ms)

        logger.info(
            "agent_run_complete",
            agent=self.agent_type.value,
            verdict=result.verdict,
            confidence=result.confidence,
            actions=len(executed),
            elapsed_ms=result.execution_time_ms,
        )

        return result


# ---------------------------------------------------------------------------
# Triage Agent
# ---------------------------------------------------------------------------

class TriageAgent(BaseAgent):
    """
    Initial alert triage and prioritization.
    Quickly classifies alerts and determines response urgency.
    """

    def __init__(self, rag_engine: RAGEngine, slm: SecuritySLM = None, **kwargs):
        super().__init__(AgentType.TRIAGE, rag_engine, slm=slm, **kwargs)

    async def plan(self, query: str) -> list[AgentAction]:
        return [
            AgentAction(
                action_type=ActionType.SEARCH,
                input_data=query,
                reasoning="Search for related security events",
            ),
            AgentAction(
                action_type=ActionType.CLASSIFY,
                input_data=query,
                reasoning="Classify alert severity using SLM",
            ),
            AgentAction(
                action_type=ActionType.CACHE_LOOKUP,
                input_data=query.split()[0] if query else "",
                reasoning="Check cache for recent related activity",
            ),
        ]

    async def reason(self, query: str, actions: list[AgentAction]) -> AgentResult:
        findings = []
        severity = "info"
        confidence = 0.5

        for action in actions:
            if action.action_type == ActionType.SEARCH and action.output_data:
                events = action.output_data
                if isinstance(events, list) and events:
                    high_sev = [
                        e for e in events
                        if e.get("metadata", {}).get("severity_id", 0) >= 4
                    ]
                    findings.append({
                        "type": "search_results",
                        "total_events": len(events),
                        "high_severity": len(high_sev),
                    })
                    if high_sev:
                        severity = "high"
                        confidence = 0.8

            elif action.action_type == ActionType.CLASSIFY and action.output_data:
                result = action.output_data
                predicted = result.get("predicted", "unknown")
                conf = result.get("confidence", 0.0)
                findings.append({
                    "type": "classification",
                    "predicted_severity": predicted,
                    "confidence": conf,
                })
                if conf > confidence:
                    confidence = conf
                    severity = predicted.lower()

        verdict = "suspicious" if severity in ("high", "critical") else "benign"

        return AgentResult(
            agent_type=self.agent_type,
            query=query,
            verdict=verdict,
            confidence=round(confidence, 4),
            severity=severity,
            summary=f"Triage analysis of '{query[:100]}': {verdict} ({severity})",
            actions=actions,
            findings=findings,
            recommendations=self._generate_recommendations(verdict, severity),
        )

    def _generate_recommendations(self, verdict: str, severity: str) -> list[str]:
        if verdict == "suspicious":
            return [
                "Escalate to Tier 2 analyst for investigation",
                "Initiate threat hunt for related IOCs",
                "Check for lateral movement indicators",
                "Review affected asset inventory",
            ]
        return [
            "Monitor for recurrence",
            "Update baseline if this is expected behavior",
        ]


# ---------------------------------------------------------------------------
# Threat Hunter Agent
# ---------------------------------------------------------------------------

class ThreatHunterAgent(BaseAgent):
    """
    Proactive threat hunting agent.
    Searches for anomalies, novel patterns, and repeated attack signatures.
    """

    # Known threat hunt hypotheses
    HUNT_HYPOTHESES = [
        {"name": "lateral_movement", "query": "authentication failure multiple hosts"},
        {"name": "data_exfil", "query": "high volume outbound transfer unusual destination"},
        {"name": "c2_beacon", "query": "periodic outbound connection fixed interval"},
        {"name": "credential_abuse", "query": "privileged account login unusual time location"},
        {"name": "malware_staging", "query": "powershell encoded command download execute"},
        {"name": "dns_tunneling", "query": "high frequency dns queries unusual subdomain length"},
    ]

    def __init__(self, rag_engine: RAGEngine, slm: SecuritySLM = None, **kwargs):
        super().__init__(AgentType.THREAT_HUNTER, rag_engine, slm=slm, **kwargs)

    async def plan(self, query: str) -> list[AgentAction]:
        actions = [
            AgentAction(
                action_type=ActionType.SEARCH,
                input_data=query,
                reasoning="Primary search for threat indicators",
            ),
        ]

        # Add correlated hunt queries
        for hypothesis in self.HUNT_HYPOTHESES[:3]:
            if any(word in query.lower() for word in hypothesis["name"].split("_")):
                actions.append(
                    AgentAction(
                        action_type=ActionType.SEARCH,
                        input_data=hypothesis["query"],
                        reasoning=f"Hunt hypothesis: {hypothesis['name']}",
                    )
                )

        actions.append(
            AgentAction(
                action_type=ActionType.CLASSIFY,
                input_data=query,
                reasoning="Classify overall threat level",
            )
        )

        return actions

    async def reason(self, query: str, actions: list[AgentAction]) -> AgentResult:
        all_events = []
        findings = []

        for action in actions:
            if action.action_type == ActionType.SEARCH and action.output_data:
                events = action.output_data if isinstance(action.output_data, list) else []
                all_events.extend(events)
                if events:
                    findings.append({
                        "hunt_query": action.input_data[:100],
                        "events_found": len(events),
                        "reasoning": action.reasoning,
                    })

        # Detect patterns
        ip_counts: dict[str, int] = {}
        for event in all_events:
            src = event.get("metadata", {}).get("src_ip", "")
            if src:
                ip_counts[src] = ip_counts.get(src, 0) + 1

        # Flag IPs with high event concentration
        suspicious_ips = {ip: count for ip, count in ip_counts.items() if count >= 3}
        if suspicious_ips:
            findings.append({
                "type": "ip_concentration",
                "suspicious_ips": suspicious_ips,
            })

        confidence = min(0.5 + len(findings) * 0.1, 0.95)
        verdict = "threat_detected" if len(findings) >= 2 else "no_threat_found"

        mitre = []
        lower_query = query.lower()
        if "lateral" in lower_query:
            mitre.append("T1021 - Remote Services")
        if "credential" in lower_query or "brute" in lower_query:
            mitre.append("T1110 - Brute Force")
        if "exfil" in lower_query:
            mitre.append("T1041 - Exfiltration Over C2 Channel")

        return AgentResult(
            agent_type=self.agent_type,
            query=query,
            verdict=verdict,
            confidence=round(confidence, 4),
            severity="high" if verdict == "threat_detected" else "low",
            summary=f"Threat hunt for '{query[:80]}': {len(findings)} findings across {len(all_events)} events",
            actions=actions,
            findings=findings,
            mitre_mappings=mitre,
            recommendations=[
                "Investigate suspicious source IPs",
                "Correlate with endpoint telemetry",
                "Check for persistence mechanisms",
            ] if verdict == "threat_detected" else [
                "Schedule recurring hunt",
                "Expand search time window",
            ],
        )


# ---------------------------------------------------------------------------
# Forensics Agent (Deep ReAct)
# ---------------------------------------------------------------------------

class ForensicsAgent(BaseAgent):
    """
    Deep-dive forensic investigation agent with full ReAct reasoning.
    Iteratively investigates attack chains, pivoting on findings.
    """

    def __init__(
        self,
        rag_engine: RAGEngine,
        slm: SecuritySLM = None,
        storage: StorageManager = None,
        max_depth: int = 10,
        **kwargs,
    ):
        super().__init__(
            AgentType.FORENSICS, rag_engine, slm=slm,
            storage=storage, max_iterations=max_depth, **kwargs,
        )

    async def plan(self, query: str) -> list[AgentAction]:
        """Build an adaptive investigation plan."""
        return [
            AgentAction(
                action_type=ActionType.SEARCH,
                input_data=query,
                reasoning="Initial evidence gathering",
            ),
            AgentAction(
                action_type=ActionType.CORRELATE,
                input_data=self._extract_ip(query),
                reasoning="Correlate attack chain from initial indicators",
            ),
            AgentAction(
                action_type=ActionType.GRAPH_QUERY,
                input_data=query,
                reasoning="Graph traversal for related entities",
            ),
            AgentAction(
                action_type=ActionType.CLASSIFY,
                input_data=query,
                reasoning="Classify overall incident severity",
            ),
        ]

    def _extract_ip(self, text: str) -> str:
        """Extract first IP address from text."""
        import re
        match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", text)
        return match.group(1) if match else text.split()[0]

    async def reason(self, query: str, actions: list[AgentAction]) -> AgentResult:
        all_evidence = []
        attack_chain = []
        graph_entities = []

        for action in actions:
            if action.action_type == ActionType.SEARCH and action.output_data:
                if isinstance(action.output_data, list):
                    all_evidence.extend(action.output_data)

            elif action.action_type == ActionType.CORRELATE and action.output_data:
                if isinstance(action.output_data, list):
                    attack_chain = action.output_data

            elif action.action_type == ActionType.GRAPH_QUERY and action.output_data:
                if isinstance(action.output_data, list):
                    graph_entities = action.output_data

        # Build forensic timeline
        timeline = []
        for event in all_evidence:
            timeline.append({
                "time": event.get("metadata", {}).get("time", ""),
                "event": event.get("text", "")[:200],
                "severity": event.get("metadata", {}).get("severity_id", 0),
            })
        timeline.sort(key=lambda x: x["time"])

        # Determine severity from evidence
        max_severity = max(
            (e.get("metadata", {}).get("severity_id", 0) for e in all_evidence),
            default=0,
        )
        severity_map = {0: "unknown", 1: "info", 2: "low", 3: "medium", 4: "high", 5: "critical", 6: "critical"}
        severity = severity_map.get(max_severity, "unknown")

        confidence = min(0.4 + len(all_evidence) * 0.05 + len(attack_chain) * 0.1, 0.95)

        findings = [
            {"type": "evidence", "count": len(all_evidence)},
            {"type": "attack_chain", "steps": len(attack_chain)},
            {"type": "graph_entities", "count": len(graph_entities)},
            {"type": "timeline", "events": len(timeline)},
        ]

        return AgentResult(
            agent_type=self.agent_type,
            query=query,
            verdict="incident_confirmed" if max_severity >= 4 else "investigation_complete",
            confidence=round(confidence, 4),
            severity=severity,
            summary=(
                f"Forensic investigation: {len(all_evidence)} evidence items, "
                f"{len(attack_chain)} chain events, severity={severity}"
            ),
            actions=actions,
            findings=findings,
            recommendations=[
                "Contain affected systems",
                "Preserve evidence for legal proceedings",
                "Initiate incident response playbook",
                "Notify stakeholders per IR policy",
            ] if max_severity >= 4 else [
                "Document findings",
                "Update detection rules",
                "Close investigation with notes",
            ],
        )


# ---------------------------------------------------------------------------
# Agent Orchestrator
# ---------------------------------------------------------------------------

class AgentOrchestrator:
    """
    Routes queries to the appropriate agent(s) and aggregates results.
    Supports multi-agent collaboration for complex investigations.
    """

    def __init__(
        self,
        rag_engine: RAGEngine,
        slm: SecuritySLM = None,
        storage: StorageManager = None,
    ):
        self.agents: dict[AgentType, BaseAgent] = {
            AgentType.TRIAGE: TriageAgent(rag_engine, slm=slm, storage=storage),
            AgentType.THREAT_HUNTER: ThreatHunterAgent(rag_engine, slm=slm, storage=storage),
            AgentType.FORENSICS: ForensicsAgent(rag_engine, slm=slm, storage=storage),
        }

    async def route(self, query: str, agent_type: AgentType = None) -> AgentResult:
        """Route query to specified or auto-detected agent."""
        if agent_type is None:
            agent_type = self._auto_route(query)

        agent = self.agents.get(agent_type)
        if not agent:
            return AgentResult(
                agent_type=agent_type,
                query=query,
                verdict="error",
                summary=f"No agent of type {agent_type.value}",
            )

        return await agent.run(query)

    def _auto_route(self, query: str) -> AgentType:
        """Auto-detect the best agent for a query."""
        lower = query.lower()

        forensic_keywords = ["investigate", "forensic", "deep dive", "timeline", "chain", "incident"]
        if any(kw in lower for kw in forensic_keywords):
            return AgentType.FORENSICS

        hunt_keywords = ["hunt", "proactive", "sweep", "lateral", "exfil", "anomaly"]
        if any(kw in lower for kw in hunt_keywords):
            return AgentType.THREAT_HUNTER

        return AgentType.TRIAGE

    async def multi_agent_analysis(self, query: str) -> list[AgentResult]:
        """Run query through all agents for comprehensive analysis."""
        results = []
        for agent_type, agent in self.agents.items():
            result = await agent.run(query)
            results.append(result)
        return results
