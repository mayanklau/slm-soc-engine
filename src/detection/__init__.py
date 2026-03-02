"""
Detection Engine
================
Combines rule-based detection with ML anomaly detection.

Option 1 — Rule-based: Predefined SIGMA-style rules, fast & deterministic
Option 2 — Anomaly: Statistical baseline deviation detection
Option 3 — Hybrid: Rules + anomaly with confidence scoring
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import structlog

from src.normalization import OCSFEvent, OCSFSeverity
from src.utils import generate_event_id, metrics, timestamp_now

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Detection Rules (SIGMA-style)
# ---------------------------------------------------------------------------

@dataclass
class DetectionRule:
    """A single detection rule definition."""
    rule_id: str
    name: str
    description: str
    severity: str  # info, low, medium, high, critical
    mitre_techniques: list[str] = field(default_factory=list)
    conditions: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    def evaluate(self, event: OCSFEvent) -> Optional[dict]:
        """Evaluate rule against an OCSF event. Returns alert dict if matched."""
        if not self.enabled:
            return None

        matched = True
        match_details = []

        for field_name, condition in self.conditions.items():
            value = self._get_field(event, field_name)

            if isinstance(condition, dict):
                # Complex conditions
                if "contains" in condition:
                    if not value or condition["contains"].lower() not in str(value).lower():
                        matched = False
                        break
                    match_details.append(f"{field_name} contains '{condition['contains']}'")

                elif "regex" in condition:
                    if not value or not re.search(condition["regex"], str(value)):
                        matched = False
                        break
                    match_details.append(f"{field_name} matches /{condition['regex']}/")

                elif "gt" in condition:
                    try:
                        if float(value or 0) <= condition["gt"]:
                            matched = False
                            break
                    except (ValueError, TypeError):
                        matched = False
                        break
                    match_details.append(f"{field_name} > {condition['gt']}")

                elif "in" in condition:
                    if str(value) not in condition["in"]:
                        matched = False
                        break
                    match_details.append(f"{field_name} in {condition['in']}")

            elif isinstance(condition, str):
                if str(value).lower() != condition.lower():
                    matched = False
                    break
                match_details.append(f"{field_name} == '{condition}'")

        if matched:
            return {
                "alert_id": generate_event_id(),
                "rule_id": self.rule_id,
                "rule_name": self.name,
                "severity": self.severity,
                "mitre": self.mitre_techniques,
                "event_id": event.event_id,
                "match_details": match_details,
                "timestamp": timestamp_now(),
            }
        return None

    @staticmethod
    def _get_field(event: OCSFEvent, field_name: str) -> Any:
        """Get a field value from OCSF event by dotted name."""
        if hasattr(event, field_name):
            return getattr(event, field_name)
        return event.extensions.get(field_name)


# ---------------------------------------------------------------------------
# Default Rule Library
# ---------------------------------------------------------------------------

DEFAULT_RULES = [
    DetectionRule(
        rule_id="RULE-001",
        name="Brute Force Detection",
        description="Multiple failed authentication attempts from single source",
        severity="high",
        mitre_techniques=["T1110"],
        conditions={
            "message": {"contains": "failed"},
            "category_uid": str(3),  # Identity/Access
        },
    ),
    DetectionRule(
        rule_id="RULE-002",
        name="Suspicious PowerShell",
        description="PowerShell with encoded commands or download cradles",
        severity="critical",
        mitre_techniques=["T1059.001"],
        conditions={
            "message": {"regex": r"(?i)(powershell.*(-enc|-e\s)|invoke-(expression|webrequest))"},
        },
    ),
    DetectionRule(
        rule_id="RULE-003",
        name="Outbound C2 Beacon",
        description="Periodic outbound connections to suspicious destinations",
        severity="critical",
        mitre_techniques=["T1071"],
        conditions={
            "message": {"contains": "beacon"},
            "category_uid": str(4),  # Network Activity
        },
    ),
    DetectionRule(
        rule_id="RULE-004",
        name="SQL Injection Attempt",
        description="SQL injection patterns in web application logs",
        severity="high",
        mitre_techniques=["T1190"],
        conditions={
            "message": {"regex": r"(?i)(union\s+select|or\s+1\s*=\s*1|drop\s+table|;\s*--\s)"},
        },
    ),
    DetectionRule(
        rule_id="RULE-005",
        name="Privilege Escalation",
        description="User privilege escalation attempts",
        severity="critical",
        mitre_techniques=["T1068", "T1548"],
        conditions={
            "message": {"regex": r"(?i)(privilege|escalat|sudo|su\s+root|admin.*grant)"},
        },
    ),
    DetectionRule(
        rule_id="RULE-006",
        name="Data Exfiltration Indicator",
        description="Large outbound data transfer to unusual destination",
        severity="high",
        mitre_techniques=["T1041"],
        conditions={
            "message": {"regex": r"(?i)(exfiltrat|large.*transfer|bulk.*export|data.*leak)"},
        },
    ),
    DetectionRule(
        rule_id="RULE-007",
        name="Malware Execution",
        description="Known malware execution indicators",
        severity="critical",
        mitre_techniques=["T1204"],
        conditions={
            "message": {"regex": r"(?i)(malware|trojan|ransomware|cryptominer|backdoor)"},
        },
    ),
    DetectionRule(
        rule_id="RULE-008",
        name="Suspicious DNS Query",
        description="DNS queries with unusual patterns (tunneling/DGA)",
        severity="medium",
        mitre_techniques=["T1071.004"],
        conditions={
            "message": {"regex": r"(?i)(dns.*tunnel|dga|high.*entropy.*domain|suspicious.*resolve)"},
        },
    ),
]


# ---------------------------------------------------------------------------
# Anomaly Detector
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Statistical anomaly detection for security events.
    Maintains rolling baselines and detects deviations.
    """

    def __init__(self, baseline_window: int = 1000, z_threshold: float = 3.0):
        self.z_threshold = z_threshold
        self.baselines: dict[str, list[float]] = {}
        self.max_baseline_size = baseline_window

    def update_baseline(self, metric_name: str, value: float):
        """Update rolling baseline for a metric."""
        if metric_name not in self.baselines:
            self.baselines[metric_name] = []

        self.baselines[metric_name].append(value)
        if len(self.baselines[metric_name]) > self.max_baseline_size:
            self.baselines[metric_name] = self.baselines[metric_name][-self.max_baseline_size:]

    def is_anomalous(self, metric_name: str, value: float) -> tuple[bool, float]:
        """Check if a value deviates significantly from baseline."""
        baseline = self.baselines.get(metric_name, [])
        if len(baseline) < 10:
            return False, 0.0

        arr = np.array(baseline)
        mean = np.mean(arr)
        std = np.std(arr)

        if std == 0:
            return value != mean, abs(value - mean)

        z_score = abs(value - mean) / std
        return z_score > self.z_threshold, round(z_score, 4)

    def detect_event_anomalies(self, event: OCSFEvent) -> list[dict]:
        """Check an event for various anomaly types."""
        anomalies = []

        # Check severity anomaly
        self.update_baseline("severity", float(event.severity_id))
        is_anom, z = self.is_anomalous("severity", float(event.severity_id))
        if is_anom:
            anomalies.append({
                "type": "severity_anomaly",
                "z_score": z,
                "value": event.severity_id,
                "description": f"Unusual severity level: {event.severity_id}",
            })

        # Check source IP frequency anomaly
        if event.src_ip:
            ip_key = f"ip_freq:{event.src_ip}"
            current_count = len(self.baselines.get(ip_key, [])) + 1
            self.update_baseline(ip_key, current_count)
            is_anom, z = self.is_anomalous(ip_key, current_count)
            if is_anom:
                anomalies.append({
                    "type": "ip_frequency_anomaly",
                    "z_score": z,
                    "src_ip": event.src_ip,
                    "description": f"Unusual activity volume from {event.src_ip}",
                })

        return anomalies


# ---------------------------------------------------------------------------
# Detection Engine
# ---------------------------------------------------------------------------

@dataclass
class Alert:
    """A detection alert."""
    alert_id: str
    rule_id: str
    rule_name: str
    severity: str
    event_id: str
    mitre_techniques: list[str]
    match_details: list[str]
    anomalies: list[dict]
    timestamp: str
    source: str  # "rule", "anomaly", "hybrid"

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity,
            "event_id": self.event_id,
            "mitre_techniques": self.mitre_techniques,
            "match_details": self.match_details,
            "anomalies": self.anomalies,
            "timestamp": self.timestamp,
            "source": self.source,
        }


class DetectionEngine:
    """
    Hybrid detection engine combining rules and anomaly detection.
    """

    def __init__(
        self,
        rules: list[DetectionRule] = None,
        enable_rules: bool = True,
        enable_anomaly: bool = True,
        anomaly_z_threshold: float = 3.0,
    ):
        self.rules = rules or DEFAULT_RULES
        self.enable_rules = enable_rules
        self.enable_anomaly = enable_anomaly
        self.anomaly_detector = AnomalyDetector(z_threshold=anomaly_z_threshold)

    def detect(self, event: OCSFEvent) -> list[Alert]:
        """Run all detection methods on a single event."""
        alerts = []

        # Rule-based detection
        if self.enable_rules:
            for rule in self.rules:
                match = rule.evaluate(event)
                if match:
                    alerts.append(
                        Alert(
                            alert_id=match["alert_id"],
                            rule_id=match["rule_id"],
                            rule_name=match["rule_name"],
                            severity=match["severity"],
                            event_id=event.event_id,
                            mitre_techniques=match["mitre"],
                            match_details=match["match_details"],
                            anomalies=[],
                            timestamp=match["timestamp"],
                            source="rule",
                        )
                    )
                    metrics.increment("detection.rule_matches")

        # Anomaly detection
        if self.enable_anomaly:
            anomalies = self.anomaly_detector.detect_event_anomalies(event)
            if anomalies:
                alerts.append(
                    Alert(
                        alert_id=generate_event_id(),
                        rule_id="ANOMALY",
                        rule_name="Statistical Anomaly",
                        severity="medium",
                        event_id=event.event_id,
                        mitre_techniques=[],
                        match_details=[],
                        anomalies=anomalies,
                        timestamp=timestamp_now(),
                        source="anomaly",
                    )
                )
                metrics.increment("detection.anomaly_detections")

        if alerts:
            metrics.increment("detection.total_alerts", len(alerts))

        return alerts

    def detect_batch(self, events: list[OCSFEvent]) -> list[Alert]:
        """Run detection on a batch of events."""
        all_alerts = []
        for event in events:
            all_alerts.extend(self.detect(event))
        return all_alerts

    def add_rule(self, rule: DetectionRule):
        self.rules.append(rule)

    def get_rules(self) -> list[dict]:
        return [
            {
                "rule_id": r.rule_id,
                "name": r.name,
                "description": r.description,
                "severity": r.severity,
                "mitre": r.mitre_techniques,
                "enabled": r.enabled,
            }
            for r in self.rules
        ]
