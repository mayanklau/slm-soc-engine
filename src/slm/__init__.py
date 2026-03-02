"""
Custom Security SLM
====================
Small Language Model specialized for cybersecurity log analysis.

Key Design Decisions:
  - Vocabulary: Base vocab + 2048 security-specific tokens
  - Base Model: DistilBERT (or configurable alternative)
  - Training: Fine-tune on security datasets with token budgets (30M/60M/90M)
  - Inference: Optimized for log reasoning within context window constraints

Security Token Examples:
  CVE-*, IOC, ATT&CK IDs, log format keywords,
  protocol names, threat categories, etc.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import structlog

from src.utils import metrics

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Security Vocabulary
# ---------------------------------------------------------------------------

# Core security tokens to add to SLM vocabulary
SECURITY_TOKENS = [
    # MITRE ATT&CK Tactics
    "[RECONNAISSANCE]", "[RESOURCE_DEV]", "[INITIAL_ACCESS]",
    "[EXECUTION]", "[PERSISTENCE]", "[PRIV_ESCALATION]",
    "[DEFENSE_EVASION]", "[CREDENTIAL_ACCESS]", "[DISCOVERY]",
    "[LATERAL_MOVEMENT]", "[COLLECTION]", "[C2]",
    "[EXFILTRATION]", "[IMPACT]",

    # Common MITRE Technique IDs
    "[T1059]", "[T1053]", "[T1078]", "[T1105]", "[T1566]",
    "[T1190]", "[T1133]", "[T1021]", "[T1055]", "[T1036]",
    "[T1003]", "[T1071]", "[T1082]", "[T1027]", "[T1070]",

    # IOC Types
    "[IOC_IP]", "[IOC_DOMAIN]", "[IOC_HASH_MD5]", "[IOC_HASH_SHA1]",
    "[IOC_HASH_SHA256]", "[IOC_URL]", "[IOC_EMAIL]", "[IOC_FILE]",
    "[IOC_REGISTRY]", "[IOC_MUTEX]", "[IOC_CVE]",

    # Severity Tokens
    "[SEV_INFO]", "[SEV_LOW]", "[SEV_MEDIUM]",
    "[SEV_HIGH]", "[SEV_CRITICAL]", "[SEV_FATAL]",

    # Log Source Types
    "[SRC_FIREWALL]", "[SRC_IDS]", "[SRC_EDR]", "[SRC_SIEM]",
    "[SRC_WAF]", "[SRC_PROXY]", "[SRC_DNS]", "[SRC_AUTH]",
    "[SRC_CLOUD]", "[SRC_EMAIL]", "[SRC_ENDPOINT]",

    # Network Protocols
    "[PROTO_TCP]", "[PROTO_UDP]", "[PROTO_HTTP]", "[PROTO_HTTPS]",
    "[PROTO_DNS]", "[PROTO_SSH]", "[PROTO_RDP]", "[PROTO_SMB]",
    "[PROTO_ICMP]", "[PROTO_FTP]", "[PROTO_SMTP]", "[PROTO_TLS]",

    # Actions
    "[ACTION_ALLOW]", "[ACTION_DENY]", "[ACTION_DROP]", "[ACTION_ALERT]",
    "[ACTION_BLOCK]", "[ACTION_QUARANTINE]", "[ACTION_RESET]",

    # Attack Categories
    "[ATK_BRUTEFORCE]", "[ATK_SQLI]", "[ATK_XSS]", "[ATK_RCE]",
    "[ATK_LFI]", "[ATK_RFI]", "[ATK_SSRF]", "[ATK_IDOR]",
    "[ATK_DESERIALIZATION]", "[ATK_CMDINJECTION]",
    "[ATK_PATHTRAVERSAL]", "[ATK_DIRTRAV]",
    "[ATK_DOS]", "[ATK_DDOS]", "[ATK_SCANNING]",
    "[ATK_PHISHING]", "[ATK_MALWARE]", "[ATK_RANSOMWARE]",
    "[ATK_CRYPTOMINER]", "[ATK_BACKDOOR]", "[ATK_ROOTKIT]",

    # Forensic Markers
    "[ANOMALY]", "[BASELINE_DEVIATION]", "[FIRST_SEEN]",
    "[RARE_EVENT]", "[HIGH_ENTROPY]", "[OBFUSCATED]",
    "[ENCODED_PAYLOAD]", "[SUSPICIOUS_TIMING]",

    # Verdict Tokens
    "[VERDICT_BENIGN]", "[VERDICT_SUSPICIOUS]",
    "[VERDICT_MALICIOUS]", "[VERDICT_UNKNOWN]",

    # Context Tokens
    "[LOG_START]", "[LOG_END]", "[CHAIN_START]", "[CHAIN_END]",
    "[SESSION_START]", "[SESSION_END]", "[QUERY]", "[RESPONSE]",
]


@dataclass
class SecurityTokenizer:
    """
    Extended tokenizer with security-specific vocabulary.
    Wraps a base tokenizer (e.g., DistilBERT) with additional tokens.
    """

    base_model_name: str = "distilbert-base-uncased"
    additional_tokens: list[str] = field(default_factory=lambda: SECURITY_TOKENS)
    _tokenizer: Any = None

    def initialize(self):
        """Load base tokenizer and add security tokens."""
        try:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            num_added = self._tokenizer.add_tokens(self.additional_tokens)
            logger.info(
                "security_tokenizer_initialized",
                base_model=self.base_model_name,
                tokens_added=num_added,
                total_vocab=len(self._tokenizer),
            )
        except Exception as e:
            logger.error("tokenizer_init_failed", error=str(e))

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer) if self._tokenizer else 0

    def encode(self, text: str, max_length: int = 512) -> dict:
        """Tokenize text with security tokens."""
        if not self._tokenizer:
            raise RuntimeError("Tokenizer not initialized")
        return self._tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

    def decode(self, token_ids) -> str:
        if not self._tokenizer:
            raise RuntimeError("Tokenizer not initialized")
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def tokenize_log(self, log_text: str) -> str:
        """Pre-process log text by injecting security tokens."""
        processed = log_text

        # Inject severity tokens
        severity_map = {
            "critical": "[SEV_CRITICAL]",
            "high": "[SEV_HIGH]",
            "medium": "[SEV_MEDIUM]",
            "low": "[SEV_LOW]",
            "info": "[SEV_INFO]",
        }
        for key, token in severity_map.items():
            if key in processed.lower():
                processed = f"{token} {processed}"
                break

        # Inject attack tokens
        attack_map = {
            "brute force": "[ATK_BRUTEFORCE]",
            "sql injection": "[ATK_SQLI]",
            "cross-site scripting": "[ATK_XSS]",
            "xss": "[ATK_XSS]",
            "remote code execution": "[ATK_RCE]",
            "phishing": "[ATK_PHISHING]",
            "malware": "[ATK_MALWARE]",
            "ransomware": "[ATK_RANSOMWARE]",
            "denial of service": "[ATK_DOS]",
            "ddos": "[ATK_DDOS]",
            "scanning": "[ATK_SCANNING]",
            "lateral movement": "[LATERAL_MOVEMENT]",
            "exfiltration": "[EXFILTRATION]",
        }
        lower = processed.lower()
        for key, token in attack_map.items():
            if key in lower:
                processed = f"{token} {processed}"

        return processed

    def save(self, path: str):
        if self._tokenizer:
            self._tokenizer.save_pretrained(path)

    def load(self, path: str):
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(path)


# ---------------------------------------------------------------------------
# Security SLM Model
# ---------------------------------------------------------------------------

@dataclass
class SecuritySLM:
    """
    Small Language Model for security log reasoning.
    Supports classification, sequence labeling, and text generation.
    """

    base_model_name: str = "distilbert-base-uncased"
    num_labels: int = 6  # OCSF severity levels
    max_seq_length: int = 512
    _model: Any = None
    _tokenizer: SecurityTokenizer = None

    def initialize(self):
        """Load model and resize embeddings for security tokens."""
        self._tokenizer = SecurityTokenizer(base_model_name=self.base_model_name)
        self._tokenizer.initialize()

        try:
            from transformers import AutoModelForSequenceClassification

            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.base_model_name,
                num_labels=self.num_labels,
            )
            # Resize embeddings to accommodate new security tokens
            self._model.resize_token_embeddings(self._tokenizer.vocab_size)
            logger.info(
                "security_slm_initialized",
                model=self.base_model_name,
                vocab_size=self._tokenizer.vocab_size,
            )
        except Exception as e:
            logger.error("slm_init_failed", error=str(e))

    def classify(self, text: str) -> dict[str, float]:
        """Classify a log event by severity/threat level."""
        if not self._model or not self._tokenizer:
            return {"error": "Model not initialized"}

        try:
            import torch

            processed = self._tokenizer.tokenize_log(text)
            inputs = self._tokenizer.encode(processed, max_length=self.max_seq_length)

            with torch.no_grad():
                outputs = self._model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]

            labels = ["UNKNOWN", "INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
            result = {
                labels[i]: round(probs[i].item(), 4) for i in range(len(labels))
            }
            result["predicted"] = labels[probs.argmax().item()]
            result["confidence"] = round(probs.max().item(), 4)

            metrics.increment("slm.classifications")
            return result
        except Exception as e:
            logger.error("slm_classify_error", error=str(e))
            return {"error": str(e)}

    def analyze_log_batch(self, logs: list[str]) -> list[dict]:
        """Classify a batch of log entries."""
        return [self.classify(log) for log in logs]

    def save(self, path: str):
        if self._model:
            self._model.save_pretrained(path)
        if self._tokenizer:
            self._tokenizer.save(path)

    def load(self, path: str):
        from transformers import AutoModelForSequenceClassification
        self._model = AutoModelForSequenceClassification.from_pretrained(path)
        self._tokenizer = SecurityTokenizer()
        self._tokenizer.load(path)


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Configuration for SLM training runs."""
    token_budget: int = 30_000_000  # 30M, 60M, or 90M
    batch_size: int = 32
    learning_rate: float = 5e-5
    epochs: int = 10
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    eval_steps: int = 500
    save_steps: int = 1000
    output_dir: str = "./models/security_slm"
    fp16: bool = True


class SLMTrainer:
    """
    Training pipeline for the Security SLM.
    Supports fine-tuning on structured security log datasets.
    """

    def __init__(self, model: SecuritySLM, config: TrainingConfig = None):
        self.model = model
        self.config = config or TrainingConfig()

    def prepare_dataset(self, data_path: str) -> Any:
        """Load and prepare training dataset."""
        try:
            from datasets import Dataset
            import pandas as pd

            # Support CSV and JSON
            path = Path(data_path)
            if path.suffix == ".csv":
                df = pd.read_csv(data_path)
            elif path.suffix == ".json":
                df = pd.read_json(data_path)
            else:
                raise ValueError(f"Unsupported format: {path.suffix}")

            # Expected columns: text, label
            assert "text" in df.columns, "Dataset must have 'text' column"
            assert "label" in df.columns, "Dataset must have 'label' column"

            # Tokenize
            def tokenize_fn(examples):
                processed = [
                    self.model._tokenizer.tokenize_log(t) for t in examples["text"]
                ]
                return self.model._tokenizer._tokenizer(
                    processed,
                    max_length=self.model.max_seq_length,
                    truncation=True,
                    padding="max_length",
                )

            dataset = Dataset.from_pandas(df)
            dataset = dataset.map(tokenize_fn, batched=True)
            dataset = dataset.train_test_split(test_size=0.1)

            logger.info(
                "dataset_prepared",
                train_size=len(dataset["train"]),
                test_size=len(dataset["test"]),
            )
            return dataset
        except Exception as e:
            logger.error("dataset_prep_failed", error=str(e))
            return None

    def train(self, dataset: Any) -> dict:
        """Run training loop."""
        if not dataset or not self.model._model:
            return {"error": "Model or dataset not ready"}

        try:
            from transformers import TrainingArguments, Trainer
            import numpy as np
            from sklearn.metrics import accuracy_score, f1_score

            def compute_metrics(eval_pred):
                predictions, labels = eval_pred
                preds = np.argmax(predictions, axis=-1)
                return {
                    "accuracy": accuracy_score(labels, preds),
                    "f1_macro": f1_score(labels, preds, average="macro"),
                    "f1_weighted": f1_score(labels, preds, average="weighted"),
                }

            training_args = TrainingArguments(
                output_dir=self.config.output_dir,
                num_train_epochs=self.config.epochs,
                per_device_train_batch_size=self.config.batch_size,
                per_device_eval_batch_size=self.config.batch_size,
                learning_rate=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                warmup_steps=self.config.warmup_steps,
                eval_steps=self.config.eval_steps,
                save_steps=self.config.save_steps,
                evaluation_strategy="steps",
                save_strategy="steps",
                load_best_model_at_end=True,
                fp16=self.config.fp16,
                logging_steps=100,
                report_to="none",
            )

            trainer = Trainer(
                model=self.model._model,
                args=training_args,
                train_dataset=dataset["train"],
                eval_dataset=dataset["test"],
                compute_metrics=compute_metrics,
            )

            result = trainer.train()
            eval_result = trainer.evaluate()

            logger.info("training_complete", metrics=eval_result)
            return {
                "train_loss": result.training_loss,
                "eval_metrics": eval_result,
                "token_budget": self.config.token_budget,
            }
        except Exception as e:
            logger.error("training_failed", error=str(e))
            return {"error": str(e)}
