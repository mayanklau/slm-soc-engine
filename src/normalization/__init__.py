"""
Log Normalization Engine
========================
Converts raw log events into OCSF (Open Cybersecurity Schema Framework) format.

Supports:
  - Syslog / RFC 5424
  - JSON structured logs
  - Windows Event Logs
  - Firewall logs (Palo Alto, Fortinet, etc.)
  - Cloud provider logs (AWS CloudTrail, Azure Activity)
  - Custom CSV formats

Output: OCSF v1.1.0 compliant normalized events.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Optional

import structlog

from src.ingestion import RawLogEvent
from src.utils import generate_event_id, metrics, timestamp_now

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# OCSF Event Model
# ---------------------------------------------------------------------------

class OCSFCategory(IntEnum):
    """OCSF Event Categories."""
    SYSTEM_ACTIVITY = 1
    FINDINGS = 2
    IDENTITY_ACCESS = 3
    NETWORK_ACTIVITY = 4
    DISCOVERY = 5
    APPLICATION_ACTIVITY = 6


class OCSFSeverity(IntEnum):
    """OCSF Severity Levels."""
    UNKNOWN = 0
    INFORMATIONAL = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    CRITICAL = 5
    FATAL = 6


@dataclass
class OCSFEvent:
    """OCSF-normalized security event."""

    # Core fields
    event_id: str = field(default_factory=generate_event_id)
    category_uid: int = OCSFCategory.SYSTEM_ACTIVITY
    class_uid: int = 0
    severity_id: int = OCSFSeverity.INFORMATIONAL
    message: str = ""
    time: str = field(default_factory=timestamp_now)

    # Source / Destination
    src_ip: Optional[str] = None
    src_port: Optional[int] = None
    dst_ip: Optional[str] = None
    dst_port: Optional[int] = None

    # Actor
    actor_user: Optional[str] = None
    actor_process: Optional[str] = None

    # Device
    device_hostname: Optional[str] = None
    device_ip: Optional[str] = None
    device_os: Optional[str] = None

    # Enrichment
    mitre_technique: Optional[str] = None
    mitre_tactic: Optional[str] = None
    ioc_type: Optional[str] = None
    ioc_value: Optional[str] = None

    # Metadata
    raw_event: str = ""
    source_type: str = ""
    source_id: str = ""
    normalized_at: str = field(default_factory=timestamp_now)
    confidence: float = 1.0

    # Flexible extension fields
    extensions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        d = {
            "event_id": self.event_id,
            "category_uid": self.category_uid,
            "class_uid": self.class_uid,
            "severity_id": self.severity_id,
            "message": self.message,
            "time": self.time,
            "src_ip": self.src_ip,
            "src_port": self.src_port,
            "dst_ip": self.dst_ip,
            "dst_port": self.dst_port,
            "actor_user": self.actor_user,
            "actor_process": self.actor_process,
            "device_hostname": self.device_hostname,
            "device_ip": self.device_ip,
            "mitre_technique": self.mitre_technique,
            "mitre_tactic": self.mitre_tactic,
            "ioc_type": self.ioc_type,
            "ioc_value": self.ioc_value,
            "raw_event": self.raw_event,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "normalized_at": self.normalized_at,
            "confidence": self.confidence,
            "extensions": self.extensions,
        }
        return {k: v for k, v in d.items() if v is not None}

    def to_embedding_text(self) -> str:
        """Generate text representation for vector embedding."""
        parts = [
            f"severity:{OCSFSeverity(self.severity_id).name}",
            self.message,
        ]
        if self.src_ip:
            parts.append(f"src:{self.src_ip}")
        if self.dst_ip:
            parts.append(f"dst:{self.dst_ip}")
        if self.actor_user:
            parts.append(f"user:{self.actor_user}")
        if self.actor_process:
            parts.append(f"process:{self.actor_process}")
        if self.mitre_technique:
            parts.append(f"technique:{self.mitre_technique}")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Log Parsers
# ---------------------------------------------------------------------------

class LogParser(ABC):
    """Abstract parser for converting raw logs to OCSF."""

    @abstractmethod
    def can_parse(self, raw: str) -> bool:
        """Check if this parser can handle the raw log line."""

    @abstractmethod
    def parse(self, event: RawLogEvent) -> OCSFEvent:
        """Parse raw log event into OCSF format."""


class JSONLogParser(LogParser):
    """Parse JSON-structured log events."""

    # Common field mappings across log sources
    FIELD_MAP = {
        "timestamp": ["timestamp", "time", "@timestamp", "eventTime", "ts"],
        "message": ["message", "msg", "description", "detail"],
        "severity": ["severity", "level", "priority", "sev"],
        "src_ip": ["src_ip", "srcAddr", "sourceIPAddress", "src", "source_ip"],
        "dst_ip": ["dst_ip", "dstAddr", "destinationIPAddress", "dst", "dest_ip"],
        "src_port": ["src_port", "srcPort", "sourcePort"],
        "dst_port": ["dst_port", "dstPort", "destinationPort"],
        "user": ["user", "userName", "userIdentity", "actor", "principal"],
        "hostname": ["hostname", "host", "deviceName", "computer"],
        "process": ["process", "processName", "exe", "program"],
    }

    SEVERITY_MAP = {
        "debug": OCSFSeverity.INFORMATIONAL,
        "info": OCSFSeverity.INFORMATIONAL,
        "notice": OCSFSeverity.LOW,
        "warning": OCSFSeverity.MEDIUM,
        "warn": OCSFSeverity.MEDIUM,
        "error": OCSFSeverity.HIGH,
        "critical": OCSFSeverity.CRITICAL,
        "alert": OCSFSeverity.CRITICAL,
        "emergency": OCSFSeverity.FATAL,
    }

    def can_parse(self, raw: str) -> bool:
        raw = raw.strip()
        return raw.startswith("{") and raw.endswith("}")

    def _extract(self, data: dict, field_type: str) -> Any:
        """Extract a value using field mapping lookup."""
        for key in self.FIELD_MAP.get(field_type, []):
            if key in data:
                return data[key]
        return None

    def parse(self, event: RawLogEvent) -> OCSFEvent:
        try:
            data = json.loads(event.raw)
        except json.JSONDecodeError:
            return OCSFEvent(
                message=event.raw,
                raw_event=event.raw,
                source_type=event.source_type.value,
                source_id=event.source_id,
                confidence=0.3,
            )

        severity_raw = str(self._extract(data, "severity") or "info").lower()
        severity = self.SEVERITY_MAP.get(severity_raw, OCSFSeverity.INFORMATIONAL)

        return OCSFEvent(
            message=str(self._extract(data, "message") or json.dumps(data)[:500]),
            severity_id=severity,
            time=str(self._extract(data, "timestamp") or event.timestamp),
            src_ip=self._extract(data, "src_ip"),
            dst_ip=self._extract(data, "dst_ip"),
            src_port=self._safe_int(self._extract(data, "src_port")),
            dst_port=self._safe_int(self._extract(data, "dst_port")),
            actor_user=self._extract(data, "user"),
            actor_process=self._extract(data, "process"),
            device_hostname=self._extract(data, "hostname"),
            raw_event=event.raw,
            source_type=event.source_type.value,
            source_id=event.source_id,
            extensions=data,
            confidence=0.9,
        )

    @staticmethod
    def _safe_int(val) -> Optional[int]:
        if val is None:
            return None
        try:
            return int(val)
        except (ValueError, TypeError):
            return None


class SyslogParser(LogParser):
    """Parse RFC 5424 / RFC 3164 syslog messages."""

    # RFC 5424 pattern
    RFC5424 = re.compile(
        r"<(\d+)>\d?\s*"
        r"(\S+)\s+"    # timestamp
        r"(\S+)\s+"    # hostname
        r"(\S+)\s+"    # app-name
        r"(\S+)\s+"    # procid
        r"(\S+)\s+"    # msgid
        r"(.*)"        # message
    )

    # RFC 3164 pattern (simpler)
    RFC3164 = re.compile(
        r"<(\d+)>"
        r"(\w{3}\s+\d+\s+\d+:\d+:\d+)\s+"  # timestamp
        r"(\S+)\s+"                           # hostname
        r"(\S+?)(?:\[(\d+)\])?:\s+"          # program[pid]
        r"(.*)"                               # message
    )

    FACILITY_MAP = {
        0: "kern", 1: "user", 2: "mail", 3: "daemon",
        4: "auth", 5: "syslog", 10: "authpriv", 13: "security",
    }

    def can_parse(self, raw: str) -> bool:
        return raw.strip().startswith("<")

    def parse(self, event: RawLogEvent) -> OCSFEvent:
        raw = event.raw.strip()

        # Try RFC 5424 first
        m = self.RFC5424.match(raw)
        if m:
            priority = int(m.group(1))
            severity = self._priority_to_severity(priority)
            facility = priority >> 3

            return OCSFEvent(
                message=m.group(7),
                severity_id=severity,
                time=m.group(2),
                device_hostname=m.group(3),
                actor_process=m.group(4),
                category_uid=(
                    OCSFCategory.IDENTITY_ACCESS
                    if facility in (4, 10, 13)
                    else OCSFCategory.SYSTEM_ACTIVITY
                ),
                raw_event=event.raw,
                source_type=event.source_type.value,
                source_id=event.source_id,
                confidence=0.85,
            )

        # Try RFC 3164
        m = self.RFC3164.match(raw)
        if m:
            priority = int(m.group(1))
            return OCSFEvent(
                message=m.group(6),
                severity_id=self._priority_to_severity(priority),
                time=m.group(2),
                device_hostname=m.group(3),
                actor_process=m.group(4),
                raw_event=event.raw,
                source_type=event.source_type.value,
                source_id=event.source_id,
                confidence=0.8,
            )

        # Fallback
        return OCSFEvent(
            message=raw,
            raw_event=event.raw,
            source_type=event.source_type.value,
            source_id=event.source_id,
            confidence=0.4,
        )

    @staticmethod
    def _priority_to_severity(priority: int) -> int:
        sev = priority & 0x07
        mapping = {
            0: OCSFSeverity.FATAL,
            1: OCSFSeverity.CRITICAL,
            2: OCSFSeverity.CRITICAL,
            3: OCSFSeverity.HIGH,
            4: OCSFSeverity.MEDIUM,
            5: OCSFSeverity.LOW,
            6: OCSFSeverity.INFORMATIONAL,
            7: OCSFSeverity.INFORMATIONAL,
        }
        return mapping.get(sev, OCSFSeverity.UNKNOWN)


class CEFParser(LogParser):
    """Parse Common Event Format (CEF) logs."""

    CEF_HEADER = re.compile(
        r"CEF:(\d+)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|(.*)"
    )

    def can_parse(self, raw: str) -> bool:
        return "CEF:" in raw[:20]

    def parse(self, event: RawLogEvent) -> OCSFEvent:
        m = self.CEF_HEADER.search(event.raw)
        if not m:
            return OCSFEvent(
                message=event.raw, raw_event=event.raw,
                source_type=event.source_type.value,
                source_id=event.source_id, confidence=0.3,
            )

        vendor, product, version, sig_id, name, severity_str, extensions_str = (
            m.group(2), m.group(3), m.group(4), m.group(5),
            m.group(6), m.group(7), m.group(8),
        )

        # Parse CEF severity (0-10) to OCSF
        try:
            cef_sev = int(severity_str)
        except ValueError:
            cef_sev = 0

        if cef_sev <= 3:
            severity = OCSFSeverity.LOW
        elif cef_sev <= 6:
            severity = OCSFSeverity.MEDIUM
        elif cef_sev <= 8:
            severity = OCSFSeverity.HIGH
        else:
            severity = OCSFSeverity.CRITICAL

        # Parse extension key=value pairs
        ext = {}
        for pair in re.findall(r"(\w+)=([^\s]+(?:\s+(?!\w+=)[^\s]+)*)", extensions_str):
            ext[pair[0]] = pair[1]

        return OCSFEvent(
            message=name,
            severity_id=severity,
            src_ip=ext.get("src"),
            dst_ip=ext.get("dst"),
            src_port=self._safe_int(ext.get("spt")),
            dst_port=self._safe_int(ext.get("dpt")),
            actor_user=ext.get("suser") or ext.get("duser"),
            device_hostname=ext.get("dvchost"),
            raw_event=event.raw,
            source_type=event.source_type.value,
            source_id=event.source_id,
            extensions={"vendor": vendor, "product": product, "sig_id": sig_id, **ext},
            confidence=0.85,
        )

    @staticmethod
    def _safe_int(val) -> Optional[int]:
        if val is None:
            return None
        try:
            return int(val)
        except (ValueError, TypeError):
            return None


class GenericParser(LogParser):
    """Fallback parser using regex pattern extraction."""

    IP_PATTERN = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
    PORT_PATTERN = re.compile(r":(\d{2,5})\b")
    USER_PATTERN = re.compile(r"(?:user|usr|login|account)[=:\s]+(\S+)", re.IGNORECASE)

    def can_parse(self, raw: str) -> bool:
        return True  # Fallback always matches

    def parse(self, event: RawLogEvent) -> OCSFEvent:
        raw = event.raw

        ips = self.IP_PATTERN.findall(raw)
        ports = self.PORT_PATTERN.findall(raw)
        user_match = self.USER_PATTERN.search(raw)

        return OCSFEvent(
            message=raw[:500],
            src_ip=ips[0] if len(ips) >= 1 else None,
            dst_ip=ips[1] if len(ips) >= 2 else None,
            src_port=int(ports[0]) if len(ports) >= 1 else None,
            dst_port=int(ports[1]) if len(ports) >= 2 else None,
            actor_user=user_match.group(1) if user_match else None,
            raw_event=event.raw,
            source_type=event.source_type.value,
            source_id=event.source_id,
            confidence=0.5,
        )


# ---------------------------------------------------------------------------
# Normalization Engine
# ---------------------------------------------------------------------------

class NormalizationEngine:
    """
    Routes raw log events through the appropriate parser chain.
    Parsers are tried in priority order; first match wins.
    """

    def __init__(self):
        self.parsers: list[LogParser] = [
            JSONLogParser(),
            SyslogParser(),
            CEFParser(),
            GenericParser(),  # Always last (fallback)
        ]

    def normalize(self, event: RawLogEvent) -> OCSFEvent:
        """Normalize a single raw log event to OCSF."""
        for parser in self.parsers:
            try:
                if parser.can_parse(event.raw):
                    result = parser.parse(event)
                    metrics.increment(
                        f"normalization.{parser.__class__.__name__}.success"
                    )
                    return result
            except Exception as e:
                logger.error(
                    "parser_error",
                    parser=parser.__class__.__name__,
                    error=str(e),
                )
                continue

        # Should not reach here due to GenericParser fallback
        return OCSFEvent(
            message=event.raw[:500],
            raw_event=event.raw,
            source_type=event.source_type.value,
            source_id=event.source_id,
            confidence=0.1,
        )

    def normalize_batch(self, events: list[RawLogEvent]) -> list[OCSFEvent]:
        """Normalize a batch of raw events."""
        results = []
        for event in events:
            results.append(self.normalize(event))
        metrics.increment("normalization.batches_processed")
        metrics.observe("normalization.batch_size", len(results))
        return results
