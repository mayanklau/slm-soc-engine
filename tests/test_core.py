"""
Test Suite for Agentic SOC
===========================
Covers: ingestion, normalization, detection, RAG, agents
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from src.ingestion import LogSourceType, RawLogEvent, LogBatch
from src.normalization import (
    NormalizationEngine,
    OCSFEvent,
    OCSFSeverity,
    JSONLogParser,
    SyslogParser,
    CEFParser,
    GenericParser,
)
from src.detection import DetectionEngine, DetectionRule, AnomalyDetector, DEFAULT_RULES
from src.prompts import PromptRegistry, TRIAGE_PROMPT
from src.utils import RateLimiter, generate_event_id, compute_hash, chunk_list


# ---------------------------------------------------------------------------
# Utility Tests
# ---------------------------------------------------------------------------

class TestUtils:
    def test_generate_event_id(self):
        id1 = generate_event_id()
        id2 = generate_event_id()
        assert id1 != id2
        assert len(id1) == 36  # UUID format

    def test_compute_hash(self):
        h = compute_hash("test data")
        assert len(h) == 64  # SHA-256 hex

    def test_chunk_list(self):
        result = chunk_list([1, 2, 3, 4, 5], 2)
        assert result == [[1, 2], [3, 4], [5]]

    def test_rate_limiter(self):
        limiter = RateLimiter(max_rate=10, window_seconds=1.0)
        acquired = sum(1 for _ in range(20) if limiter.acquire())
        assert acquired <= 11  # 10 + 1 for refill tolerance


# ---------------------------------------------------------------------------
# Ingestion Tests
# ---------------------------------------------------------------------------

class TestIngestion:
    def test_raw_log_event_creation(self):
        event = RawLogEvent(
            raw='{"msg": "test"}',
            source_type=LogSourceType.API,
            source_id="test",
        )
        assert event.event_id
        assert event.source_type == LogSourceType.API
        d = event.to_dict()
        assert "raw" in d

    def test_log_batch(self):
        batch = LogBatch()
        assert batch.size == 0
        batch.add(
            RawLogEvent(raw="test", source_type=LogSourceType.FILE, source_id="f1")
        )
        assert batch.size == 1


# ---------------------------------------------------------------------------
# Normalization Tests
# ---------------------------------------------------------------------------

class TestNormalization:
    def setup_method(self):
        self.engine = NormalizationEngine()

    def test_json_log_parsing(self):
        raw = RawLogEvent(
            raw='{"message": "Failed login", "severity": "high", "src_ip": "10.0.0.1"}',
            source_type=LogSourceType.API,
            source_id="test",
        )
        result = self.engine.normalize(raw)
        assert isinstance(result, OCSFEvent)
        assert result.src_ip == "10.0.0.1"
        assert result.severity_id == OCSFSeverity.HIGH
        assert "Failed login" in result.message

    def test_syslog_parsing(self):
        raw = RawLogEvent(
            raw="<34>Oct 11 22:14:15 mymachine su: 'su root' failed for user1",
            source_type=LogSourceType.SYSLOG,
            source_id="syslog",
        )
        result = self.engine.normalize(raw)
        assert result.device_hostname == "mymachine"
        assert result.confidence >= 0.7

    def test_cef_parsing(self):
        raw = RawLogEvent(
            raw="CEF:0|Vendor|Product|1.0|100|SQL Injection|9|src=10.0.0.1 dst=10.0.0.2 spt=443 dpt=80",
            source_type=LogSourceType.API,
            source_id="test",
        )
        result = self.engine.normalize(raw)
        assert result.src_ip == "10.0.0.1"
        assert result.dst_ip == "10.0.0.2"
        assert result.severity_id >= OCSFSeverity.CRITICAL

    def test_generic_fallback(self):
        raw = RawLogEvent(
            raw="Random log: connection from 192.168.1.1:8080 to 10.0.0.5:443 user=admin",
            source_type=LogSourceType.FILE,
            source_id="file",
        )
        result = self.engine.normalize(raw)
        assert result.src_ip == "192.168.1.1"
        assert result.dst_ip == "10.0.0.5"
        assert result.actor_user == "admin"

    def test_embedding_text(self):
        event = OCSFEvent(
            message="Failed login attempt",
            severity_id=OCSFSeverity.HIGH,
            src_ip="10.0.0.1",
            actor_user="admin",
        )
        text = event.to_embedding_text()
        assert "HIGH" in text
        assert "10.0.0.1" in text
        assert "admin" in text

    def test_batch_normalization(self):
        events = [
            RawLogEvent(raw='{"message": "event1"}', source_type=LogSourceType.API, source_id="t"),
            RawLogEvent(raw='{"message": "event2"}', source_type=LogSourceType.API, source_id="t"),
        ]
        results = self.engine.normalize_batch(events)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Detection Tests
# ---------------------------------------------------------------------------

class TestDetection:
    def setup_method(self):
        self.engine = DetectionEngine()

    def test_brute_force_rule(self):
        event = OCSFEvent(
            message="Failed authentication attempt for user admin",
            category_uid=3,
            severity_id=OCSFSeverity.MEDIUM,
        )
        alerts = self.engine.detect(event)
        rule_alerts = [a for a in alerts if a.source == "rule"]
        assert len(rule_alerts) >= 1
        assert any("RULE-001" in a.rule_id for a in rule_alerts)

    def test_powershell_rule(self):
        event = OCSFEvent(
            message="powershell -EncodedCommand ZWNobyAiSGVsbG8i",
            severity_id=OCSFSeverity.HIGH,
        )
        alerts = self.engine.detect(event)
        rule_alerts = [a for a in alerts if a.rule_id == "RULE-002"]
        assert len(rule_alerts) >= 1

    def test_sql_injection_rule(self):
        event = OCSFEvent(
            message="GET /api?id=1 UNION SELECT username,password FROM users --",
            severity_id=OCSFSeverity.HIGH,
        )
        alerts = self.engine.detect(event)
        assert any(a.rule_id == "RULE-004" for a in alerts)

    def test_no_false_positive_on_benign(self):
        event = OCSFEvent(
            message="User john accessed document report.pdf successfully",
            severity_id=OCSFSeverity.INFORMATIONAL,
        )
        alerts = self.engine.detect(event)
        rule_alerts = [a for a in alerts if a.source == "rule"]
        assert len(rule_alerts) == 0

    def test_custom_rule_addition(self):
        rule = DetectionRule(
            rule_id="CUSTOM-001",
            name="Test Rule",
            description="Test",
            severity="low",
            conditions={"message": {"contains": "test_pattern_xyz"}},
        )
        self.engine.add_rule(rule)
        event = OCSFEvent(message="Found test_pattern_xyz in logs")
        alerts = self.engine.detect(event)
        assert any(a.rule_id == "CUSTOM-001" for a in alerts)

    def test_anomaly_detector(self):
        detector = AnomalyDetector(baseline_window=100, z_threshold=2.0)
        # Build baseline with low values
        for _ in range(100):
            detector.update_baseline("test_metric", 1.0)
        # Check anomaly for high value
        is_anom, z = detector.is_anomalous("test_metric", 100.0)
        assert is_anom
        assert z > 2.0


# ---------------------------------------------------------------------------
# Prompt Tests
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_registry_list(self):
        registry = PromptRegistry()
        templates = registry.list_templates()
        assert len(templates) >= 5

    def test_triage_prompt_render(self):
        result = TRIAGE_PROMPT.render(
            query="Investigate brute force on 10.0.0.1",
            context="[log data here]",
            classification="HIGH",
            related_count="15",
        )
        assert "brute force" in result
        assert "[INSTRUCTION]" in result

    def test_missing_param_raises(self):
        with pytest.raises(ValueError, match="Missing required"):
            TRIAGE_PROMPT.render(query="test")  # Missing other params


# ---------------------------------------------------------------------------
# Integration-style Tests (with mocks)
# ---------------------------------------------------------------------------

class TestRawLogEventSerialization:
    def test_roundtrip(self):
        event = RawLogEvent(
            raw='{"msg": "hello"}',
            source_type=LogSourceType.KAFKA,
            source_id="kafka-1",
            metadata={"topic": "soc-raw-logs"},
        )
        d = event.to_dict()
        assert d["source_type"] == "kafka"
        assert d["metadata"]["topic"] == "soc-raw-logs"


class TestOCSFEventSerialization:
    def test_to_dict_filters_none(self):
        event = OCSFEvent(
            message="test",
            src_ip="10.0.0.1",
            # dst_ip is None by default
        )
        d = event.to_dict()
        assert "src_ip" in d
        assert "dst_ip" not in d  # None values excluded

    def test_ocsf_severity_mapping(self):
        assert OCSFSeverity.CRITICAL == 5
        assert OCSFSeverity.INFORMATIONAL == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
