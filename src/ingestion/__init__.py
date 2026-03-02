"""
Log Ingestion Layer
====================
Target: ~1,000 EPS (~28.6M events/day, ~9-10 GB/day)
Scalable to 10k EPS with horizontal partitioning.

Supports multiple sources:
  - Kafka consumer (primary high-throughput path)
  - Syslog receiver (UDP/TCP)
  - File watcher (directory monitoring)

Key Design:
  - SLM cannot load all logs into context
  - Ingestion feeds normalization → storage for query-specific retrieval
  - Batch processing with configurable batch size and timeout
"""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import structlog

from src.utils import RateLimiter, generate_event_id, metrics, timestamp_now

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class LogSourceType(str, Enum):
    KAFKA = "kafka"
    SYSLOG = "syslog"
    FILE = "file"
    API = "api"


@dataclass
class RawLogEvent:
    """Represents a single raw log event before normalization."""
    raw: str
    source_type: LogSourceType
    source_id: str
    event_id: str = field(default_factory=generate_event_id)
    timestamp: str = field(default_factory=timestamp_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "raw": self.raw,
            "source_type": self.source_type.value,
            "source_id": self.source_id,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class LogBatch:
    """A batch of raw log events for efficient processing."""
    events: list[RawLogEvent] = field(default_factory=list)
    created_at: str = field(default_factory=timestamp_now)
    batch_id: str = field(default_factory=generate_event_id)

    @property
    def size(self) -> int:
        return len(self.events)

    def add(self, event: RawLogEvent):
        self.events.append(event)


# ---------------------------------------------------------------------------
# Abstract Source Interface
# ---------------------------------------------------------------------------

class LogSource(ABC):
    """Abstract base class for log ingestion sources."""

    def __init__(self, source_id: str, source_type: LogSourceType):
        self.source_id = source_id
        self.source_type = source_type
        self._running = False

    @abstractmethod
    async def connect(self):
        """Initialize connection to the log source."""

    @abstractmethod
    async def consume(self) -> AsyncIterator[RawLogEvent]:
        """Yield raw log events from the source."""

    @abstractmethod
    async def disconnect(self):
        """Clean up connection resources."""

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.disconnect()


# ---------------------------------------------------------------------------
# Kafka Source
# ---------------------------------------------------------------------------

class KafkaLogSource(LogSource):
    """
    High-throughput Kafka consumer for log ingestion.
    Primary path for production deployments.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topics: list[str] = None,
        consumer_group: str = "soc-ingestion",
    ):
        super().__init__(source_id="kafka-primary", source_type=LogSourceType.KAFKA)
        self.bootstrap_servers = bootstrap_servers
        self.topics = topics or ["soc-raw-logs"]
        self.consumer_group = consumer_group
        self._consumer = None

    async def connect(self):
        """Initialize Kafka consumer."""
        try:
            from confluent_kafka import Consumer

            self._consumer = Consumer(
                {
                    "bootstrap.servers": self.bootstrap_servers,
                    "group.id": self.consumer_group,
                    "auto.offset.reset": "latest",
                    "enable.auto.commit": True,
                    "max.poll.interval.ms": 300000,
                }
            )
            self._consumer.subscribe(self.topics)
            self._running = True
            logger.info("kafka_source_connected", topics=self.topics)
        except ImportError:
            logger.warning("confluent_kafka not installed, using mock consumer")
            self._running = True

    async def consume(self) -> AsyncIterator[RawLogEvent]:
        """Consume messages from Kafka topics."""
        while self._running:
            if self._consumer:
                msg = self._consumer.poll(timeout=1.0)
                if msg is None:
                    await asyncio.sleep(0.01)
                    continue
                if msg.error():
                    logger.error("kafka_consume_error", error=str(msg.error()))
                    continue

                yield RawLogEvent(
                    raw=msg.value().decode("utf-8", errors="replace"),
                    source_type=self.source_type,
                    source_id=self.source_id,
                    metadata={
                        "topic": msg.topic(),
                        "partition": msg.partition(),
                        "offset": msg.offset(),
                    },
                )
                metrics.increment("ingestion.kafka.events")
            else:
                await asyncio.sleep(1)

    async def disconnect(self):
        self._running = False
        if self._consumer:
            self._consumer.close()
        logger.info("kafka_source_disconnected")


# ---------------------------------------------------------------------------
# File Watcher Source
# ---------------------------------------------------------------------------

class FileLogSource(LogSource):
    """
    Watch directories for new log files and tail them.
    Useful for development and file-based log collection.
    """

    def __init__(self, watch_dirs: list[str] = None, patterns: list[str] = None):
        super().__init__(source_id="file-watcher", source_type=LogSourceType.FILE)
        self.watch_dirs = [Path(d) for d in (watch_dirs or ["./data/sample_logs"])]
        self.patterns = patterns or ["*.log", "*.json"]
        self._file_positions: dict[str, int] = {}

    async def connect(self):
        for d in self.watch_dirs:
            d.mkdir(parents=True, exist_ok=True)
        self._running = True
        logger.info("file_source_connected", dirs=[str(d) for d in self.watch_dirs])

    async def consume(self) -> AsyncIterator[RawLogEvent]:
        """Poll watched directories for new log lines."""
        while self._running:
            for watch_dir in self.watch_dirs:
                for pattern in self.patterns:
                    for log_file in watch_dir.glob(pattern):
                        file_key = str(log_file)
                        pos = self._file_positions.get(file_key, 0)

                        try:
                            with open(log_file, "r") as f:
                                f.seek(pos)
                                for line in f:
                                    line = line.strip()
                                    if line:
                                        yield RawLogEvent(
                                            raw=line,
                                            source_type=self.source_type,
                                            source_id=file_key,
                                            metadata={"filename": log_file.name},
                                        )
                                        metrics.increment("ingestion.file.events")
                                self._file_positions[file_key] = f.tell()
                        except Exception as e:
                            logger.error("file_read_error", file=file_key, error=str(e))

            await asyncio.sleep(1.0)

    async def disconnect(self):
        self._running = False
        logger.info("file_source_disconnected")


# ---------------------------------------------------------------------------
# Syslog Source (UDP)
# ---------------------------------------------------------------------------

class SyslogSource(LogSource):
    """UDP/TCP syslog receiver."""

    def __init__(self, host: str = "0.0.0.0", port: int = 514):
        super().__init__(source_id="syslog-receiver", source_type=LogSourceType.SYSLOG)
        self.host = host
        self.port = port
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=10000)

    async def connect(self):
        """Start UDP syslog listener."""
        loop = asyncio.get_event_loop()

        class SyslogProtocol(asyncio.DatagramProtocol):
            def __init__(self, queue):
                self.queue = queue

            def datagram_received(self, data, addr):
                try:
                    self.queue.put_nowait(
                        RawLogEvent(
                            raw=data.decode("utf-8", errors="replace"),
                            source_type=LogSourceType.SYSLOG,
                            source_id=f"syslog-{addr[0]}:{addr[1]}",
                            metadata={"remote_addr": addr[0], "remote_port": addr[1]},
                        )
                    )
                except asyncio.QueueFull:
                    pass  # Drop if queue is full

        try:
            transport, _ = await loop.create_datagram_endpoint(
                lambda: SyslogProtocol(self._queue),
                local_addr=(self.host, self.port),
            )
            self._running = True
            logger.info("syslog_source_connected", host=self.host, port=self.port)
        except Exception as e:
            logger.warning("syslog_bind_failed", error=str(e))
            self._running = True  # Still mark running for graceful handling

    async def consume(self) -> AsyncIterator[RawLogEvent]:
        while self._running:
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                metrics.increment("ingestion.syslog.events")
                yield event
            except asyncio.TimeoutError:
                continue

    async def disconnect(self):
        self._running = False
        logger.info("syslog_source_disconnected")


# ---------------------------------------------------------------------------
# Ingestion Pipeline Orchestrator
# ---------------------------------------------------------------------------

class IngestionPipeline:
    """
    Orchestrates multiple log sources into batched output.
    Implements rate limiting and batch assembly.
    """

    def __init__(
        self,
        sources: list[LogSource] = None,
        batch_size: int = 100,
        batch_timeout_ms: int = 500,
        max_eps: int = 1000,
        on_batch: Callable[[LogBatch], Any] = None,
    ):
        self.sources = sources or []
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout_ms / 1000.0
        self.rate_limiter = RateLimiter(max_eps)
        self.on_batch = on_batch or self._default_batch_handler
        self._running = False
        self._event_queue: asyncio.Queue = asyncio.Queue(maxsize=50000)

    async def _default_batch_handler(self, batch: LogBatch):
        logger.info("batch_ready", batch_id=batch.batch_id, size=batch.size)

    async def _source_worker(self, source: LogSource):
        """Worker coroutine for a single log source."""
        try:
            async with source:
                async for event in source.consume():
                    if not self._running:
                        break
                    if self.rate_limiter.acquire():
                        await self._event_queue.put(event)
                    else:
                        metrics.increment("ingestion.rate_limited")
        except Exception as e:
            logger.error("source_worker_error", source=source.source_id, error=str(e))

    async def _batch_assembler(self):
        """Assemble events into batches by size or timeout."""
        current_batch = LogBatch()
        last_flush = time.monotonic()

        while self._running:
            try:
                event = await asyncio.wait_for(
                    self._event_queue.get(), timeout=self.batch_timeout
                )
                current_batch.add(event)
            except asyncio.TimeoutError:
                pass

            now = time.monotonic()
            should_flush = (
                current_batch.size >= self.batch_size
                or (current_batch.size > 0 and now - last_flush >= self.batch_timeout)
            )

            if should_flush and current_batch.size > 0:
                await self.on_batch(current_batch)
                metrics.increment("ingestion.batches_flushed")
                metrics.observe("ingestion.batch_size", current_batch.size)
                current_batch = LogBatch()
                last_flush = now

        # Flush remaining
        if current_batch.size > 0:
            await self.on_batch(current_batch)

    async def start(self):
        """Start the ingestion pipeline."""
        self._running = True
        logger.info(
            "ingestion_pipeline_started",
            sources=len(self.sources),
            batch_size=self.batch_size,
        )

        tasks = [
            asyncio.create_task(self._source_worker(source)) for source in self.sources
        ]
        tasks.append(asyncio.create_task(self._batch_assembler()))

        await asyncio.gather(*tasks, return_exceptions=True)

    async def stop(self):
        """Stop the ingestion pipeline gracefully."""
        self._running = False
        for source in self.sources:
            source._running = False
        logger.info("ingestion_pipeline_stopped")
