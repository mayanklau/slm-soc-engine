#!/usr/bin/env python3
"""
Demo script: Run the full Agentic SOC pipeline on sample logs.
Usage: python scripts/demo_pipeline.py
"""

import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion import LogSourceType, RawLogEvent
from src.normalization import NormalizationEngine
from src.detection import DetectionEngine
from src.storage import StorageManager, VectorStore, CacheStore, GraphStore


async def main():
    print("=" * 70)
    print("  AGENTIC SOC — Pipeline Demo")
    print("=" * 70)

    # 1. Load sample logs
    log_file = Path(__file__).parent.parent / "data" / "sample_logs" / "attack_scenario.log"
    if not log_file.exists():
        print(f"[!] Sample log file not found: {log_file}")
        return

    with open(log_file) as f:
        raw_lines = [line.strip() for line in f if line.strip()]

    print(f"\n[1] INGESTION — Loaded {len(raw_lines)} raw log events")

    raw_events = [
        RawLogEvent(raw=line, source_type=LogSourceType.FILE, source_id="demo")
        for line in raw_lines
    ]

    # 2. Normalize
    normalizer = NormalizationEngine()
    normalized = normalizer.normalize_batch(raw_events)
    print(f"[2] NORMALIZATION — Produced {len(normalized)} OCSF events")
    for i, event in enumerate(normalized[:3]):
        print(f"    Event {i+1}: severity={event.severity_id} | {event.message[:80]}")

    # 3. Detection
    detector = DetectionEngine()
    all_alerts = detector.detect_batch(normalized)
    print(f"\n[3] DETECTION — Generated {len(all_alerts)} alerts")
    for alert in all_alerts:
        print(f"    [{alert.severity.upper()}] {alert.rule_name}: {alert.match_details}")

    # 4. Storage (in-memory for demo)
    print("\n[4] STORAGE — Initializing in-memory stores...")
    storage = StorageManager(
        vector_store=VectorStore(),
        cache_store=CacheStore(),
        graph_store=GraphStore(),
    )
    await storage.vector.initialize()

    store_result = await storage.store_events(normalized)
    print(f"    Stored: vector={store_result['vector']}, graph={store_result['graph']}, cache={store_result['cache']}")

    # 5. RAG retrieval
    print("\n[5] RAG RETRIEVAL — Querying for brute force indicators...")
    from src.rag import RAGEngine

    rag = RAGEngine(storage=storage)
    results = await rag.retrieve("failed authentication brute force", top_k=5)
    print(f"    Retrieved {len(results)} relevant events")
    for r in results[:3]:
        print(f"    Score={r.final_score:.3f} | {r.event.get('text', '')[:80]}")

    # 6. Summary
    print("\n" + "=" * 70)
    print("  PIPELINE SUMMARY")
    print("=" * 70)
    print(f"  Raw events ingested:  {len(raw_lines)}")
    print(f"  OCSF events:          {len(normalized)}")
    print(f"  Alerts generated:     {len(all_alerts)}")
    severity_counts = {}
    for a in all_alerts:
        severity_counts[a.severity] = severity_counts.get(a.severity, 0) + 1
    for sev, count in sorted(severity_counts.items()):
        print(f"    {sev}: {count}")
    print(f"  RAG results:          {len(results)}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
