# SLM SOC Engine — SLM-based Log Analysis System

## Architecture Overview

```
Log Ingestion (1000+ EPS)
        ↓
  Normalization (OCSF)
        ↓
  Storage Layer
  (Vector DB / Graph DB / Cache)
        ↓
  RAG Retrieval Engine
        ↓
  Security SLM (Custom Tokens)
        ↓
  Agent Toolchain
        ↓
  Detection / Insights / Response
```

## System Specifications

| Metric | Target |
|---|---|
| Ingestion Rate | ~1,000 EPS (scalable to 10k) |
| Daily Volume | ~28.6M events (~9-10 GB/day) |
| Storage | Vector DB + Graph DB + Redis Cache |
| Model | Custom Security SLM (DistilBERT-based) |
| Retrieval | RAG with multi-strategy chunking |

## Project Structure

```
slm-soc-engine/
├── src/
│   ├── ingestion/        # Log ingestion pipeline (Kafka/file/syslog)
│   ├── normalization/    # Log normalization to OCSF standard
│   ├── storage/          # Vector DB, Graph DB, Redis cache
│   ├── rag/              # RAG retrieval engine
│   ├── slm/              # Security SLM (tokenizer, model, training)
│   ├── agents/           # Sub-agents (triage, threat hunt, forensics)
│   ├── detection/        # Detection engine & pattern matching
│   ├── api/              # FastAPI REST endpoints
│   ├── prompts/          # Prompt templates for agent reasoning
│   └── utils/            # Shared utilities
├── config/               # Configuration files
├── data/                 # Attack patterns, sample logs, training data
├── tests/                # Test suite
├── scripts/              # Operational scripts
└── docs/                 # Documentation
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp config/settings.example.yaml config/settings.yaml

# 3. Start infrastructure (Redis, ChromaDB)
docker-compose up -d

# 4. Run the system
python -m src.api.main

# 5. Run tests
pytest tests/ -v
```

## Research Tracks

1. **Clean Training Data** — Token budget experiments (30M / 60M / 90M)
2. **Attack Pattern Library** — MITRE ATT&CK mapped detection rules
3. **RAG Architecture** — Chunking, similarity, ranking experiments
4. **Query Evaluation** — Precision/recall/AUC benchmarking
5. **Custom Security SLM** — Vocabulary design + fine-tuning
6. **Prompt Engineering** — Domain-expert prompt framework
