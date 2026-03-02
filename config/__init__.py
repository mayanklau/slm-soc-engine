"""Configuration loader for Agentic SOC."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings


def load_yaml_config(path: str = None) -> dict:
    """Load YAML configuration file."""
    if path is None:
        path = os.environ.get(
            "SOC_CONFIG_PATH",
            str(Path(__file__).parent.parent.parent / "config" / "settings.yaml"),
        )
    with open(path, "r") as f:
        return yaml.safe_load(f)


class IngestionConfig(BaseModel):
    max_eps: int = 1000
    batch_size: int = 100
    batch_timeout_ms: int = 500


class VectorDBConfig(BaseModel):
    provider: str = "chromadb"
    host: str = "localhost"
    port: int = 8000
    collection: str = "soc_logs"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384


class GraphDBConfig(BaseModel):
    provider: str = "neo4j"
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "changeme"


class CacheConfig(BaseModel):
    provider: str = "redis"
    url: str = "redis://localhost:6379"
    ttl_seconds: int = 3600


class RAGConfig(BaseModel):
    default_chunking_strategy: str = "time_window"
    similarity_algorithm: str = "cosine"
    top_k: int = 20
    score_threshold: float = 0.65


class SLMConfig(BaseModel):
    base_model: str = "distilbert-base-uncased"
    security_vocab_size: int = 2048
    max_sequence_length: int = 512


class AgentConfig(BaseModel):
    confidence_threshold: float = 0.7
    max_reasoning_steps: int = 5
    react_max_iterations: int = 8


class Settings(BaseSettings):
    """Global settings assembled from YAML + environment."""

    ingestion: IngestionConfig = IngestionConfig()
    vector_db: VectorDBConfig = VectorDBConfig()
    graph_db: GraphDBConfig = GraphDBConfig()
    cache: CacheConfig = CacheConfig()
    rag: RAGConfig = RAGConfig()
    slm: SLMConfig = SLMConfig()
    agents: AgentConfig = AgentConfig()

    @classmethod
    def from_yaml(cls, path: str = None) -> "Settings":
        raw = load_yaml_config(path)
        return cls(
            ingestion=IngestionConfig(**raw.get("ingestion", {})),
            vector_db=VectorDBConfig(**raw.get("storage", {}).get("vector_db", {})),
            graph_db=GraphDBConfig(**raw.get("storage", {}).get("graph_db", {})),
            cache=CacheConfig(**raw.get("storage", {}).get("cache", {})),
            rag=RAGConfig(
                default_chunking_strategy=raw.get("rag", {})
                .get("chunking", {})
                .get("default_strategy", "time_window"),
                **{
                    k: v
                    for k, v in raw.get("rag", {}).get("retrieval", {}).items()
                },
            ),
            slm=SLMConfig(**raw.get("slm", {})),
        )


# Global singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        try:
            _settings = Settings.from_yaml()
        except FileNotFoundError:
            _settings = Settings()
    return _settings
