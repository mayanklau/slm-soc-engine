"""
Prompt Engineering Framework
=============================
Domain-expert prompt templates for SOC agent reasoning.

Structure: Prompt = Instruction + Tool Call + Data Context

Process:
  1. Security specialist intuition captured in templates
  2. Templates parameterized with runtime data
  3. Prompts drive SLM reasoning quality
"""

from __future__ import annotations

from dataclasses import dataclass, field
from string import Template
from typing import Any


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

@dataclass
class PromptTemplate:
    """A parameterized prompt template."""
    name: str
    description: str
    template: str
    required_params: list[str] = field(default_factory=list)

    def render(self, **kwargs) -> str:
        """Render template with provided parameters."""
        missing = [p for p in self.required_params if p not in kwargs]
        if missing:
            raise ValueError(f"Missing required parameters: {missing}")
        return Template(self.template).safe_substitute(**kwargs)


# ---------------------------------------------------------------------------
# SOC Prompt Library
# ---------------------------------------------------------------------------

TRIAGE_PROMPT = PromptTemplate(
    name="triage_analysis",
    description="Initial alert triage and classification",
    template="""
[INSTRUCTION]
You are a SOC Tier 1 analyst performing initial triage on a security alert.
Analyze the provided log events and classify the alert severity.

Your analysis must:
1. Identify the type of security event
2. Determine if this is a true positive or false positive
3. Assess the potential impact
4. Recommend immediate actions

[QUERY]
$query

[CONTEXT — Retrieved Log Events]
$context

[TOOL RESULTS]
Classification: $classification
Related Events: $related_count

[OUTPUT FORMAT]
Verdict: [true_positive | false_positive | needs_investigation]
Severity: [info | low | medium | high | critical]
Confidence: [0.0 - 1.0]
Summary: <brief analysis>
Recommended Actions:
- <action 1>
- <action 2>
MITRE ATT&CK: <technique IDs if applicable>
""",
    required_params=["query", "context", "classification", "related_count"],
)


THREAT_HUNT_PROMPT = PromptTemplate(
    name="threat_hunt",
    description="Proactive threat hunting analysis",
    template="""
[INSTRUCTION]
You are a threat hunter investigating potential security threats.
Analyze the log data for indicators of compromise (IOCs) and attack patterns.

Hunt Hypothesis: $hypothesis

Focus on:
1. Anomalous patterns that deviate from baseline
2. Known attack technique indicators (MITRE ATT&CK)
3. Lateral movement or data exfiltration signals
4. Novel attack patterns not matching known signatures

[QUERY]
$query

[CONTEXT — Retrieved Log Events]
$context

[BASELINE DATA]
Normal event rate: $baseline_rate events/hour
Known good IPs: $known_good_ips
Time window: $time_window

[OUTPUT FORMAT]
Hunt Result: [threat_found | clean | inconclusive]
Threat Type: <description>
Confidence: [0.0 - 1.0]
IOCs Found:
- <ioc_type>: <ioc_value>
Attack Chain:
1. <step>
2. <step>
Recommended Follow-up:
- <action>
""",
    required_params=["query", "context", "hypothesis", "baseline_rate", "known_good_ips", "time_window"],
)


FORENSICS_PROMPT = PromptTemplate(
    name="forensic_analysis",
    description="Deep forensic investigation with evidence chain",
    template="""
[INSTRUCTION]
You are a digital forensics investigator conducting a deep-dive analysis.
Maintain strict evidence chain and document all findings.

Investigation Scope: $scope

Your analysis must:
1. Establish a timeline of events
2. Identify the initial attack vector
3. Map the full attack chain
4. Document all evidence with timestamps
5. Determine the scope of compromise

[QUERY]
$query

[EVIDENCE — Primary Log Events]
$primary_evidence

[EVIDENCE — Correlated Events]
$correlated_evidence

[EVIDENCE — Attack Chain (Graph)]
$attack_chain

[TOOL CALL RESULTS]
$tool_results

[OUTPUT FORMAT]
Investigation Status: [active | complete | escalated]
Timeline:
  T+0: <initial event>
  T+N: <subsequent events>
Attack Vector: <description>
Scope of Compromise:
  Systems: <list>
  Accounts: <list>
  Data: <description>
MITRE ATT&CK Mapping:
  - Tactic: <tactic> | Technique: <technique>
Evidence Preservation:
  - <evidence item and location>
Recommendations:
  - <containment action>
  - <remediation step>
""",
    required_params=["query", "scope", "primary_evidence", "correlated_evidence", "attack_chain", "tool_results"],
)


DETECTION_TUNING_PROMPT = PromptTemplate(
    name="detection_tuning",
    description="Analyze detection rule effectiveness and suggest improvements",
    template="""
[INSTRUCTION]
You are a detection engineer evaluating rule effectiveness.
Analyze the provided alert data and suggest improvements.

[RULE UNDER REVIEW]
Rule ID: $rule_id
Rule Name: $rule_name
Current Conditions: $conditions

[PERFORMANCE METRICS]
True Positives: $true_positives
False Positives: $false_positives
False Negatives: $false_negatives
Precision: $precision
Recall: $recall

[SAMPLE MATCHED EVENTS]
$matched_events

[SAMPLE MISSED EVENTS]
$missed_events

[OUTPUT FORMAT]
Assessment: [effective | needs_tuning | replace | disable]
Issues:
- <issue description>
Suggested Changes:
- <modification>
New Rule Proposal (if applicable):
  conditions: <updated conditions>
Expected Impact:
  Precision change: <estimate>
  Recall change: <estimate>
""",
    required_params=[
        "rule_id", "rule_name", "conditions",
        "true_positives", "false_positives", "false_negatives",
        "precision", "recall", "matched_events", "missed_events",
    ],
)


LOG_ANALYSIS_PROMPT = PromptTemplate(
    name="log_analysis",
    description="General security log analysis",
    template="""
[INSTRUCTION]
Analyze the following security log events and provide insights.

[QUERY]
$query

[LOG DATA]
$log_data

[ANALYSIS REQUIREMENTS]
- Identify any security-relevant findings
- Highlight anomalies or suspicious patterns
- Map to MITRE ATT&CK framework where applicable
- Provide confidence scores for findings

[OUTPUT FORMAT]
Findings:
1. <finding with confidence score>
2. <finding with confidence score>
Risk Assessment: [none | low | medium | high | critical]
Recommendations:
- <actionable recommendation>
""",
    required_params=["query", "log_data"],
)


# ---------------------------------------------------------------------------
# Prompt Registry
# ---------------------------------------------------------------------------

class PromptRegistry:
    """Registry for managing and retrieving prompt templates."""

    def __init__(self):
        self._prompts: dict[str, PromptTemplate] = {}
        self._register_defaults()

    def _register_defaults(self):
        for prompt in [
            TRIAGE_PROMPT, THREAT_HUNT_PROMPT, FORENSICS_PROMPT,
            DETECTION_TUNING_PROMPT, LOG_ANALYSIS_PROMPT,
        ]:
            self.register(prompt)

    def register(self, template: PromptTemplate):
        self._prompts[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        if name not in self._prompts:
            raise KeyError(f"Prompt template '{name}' not found")
        return self._prompts[name]

    def list_templates(self) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "required_params": t.required_params,
            }
            for t in self._prompts.values()
        ]

    def render(self, name: str, **kwargs) -> str:
        return self.get(name).render(**kwargs)


# Global registry
prompt_registry = PromptRegistry()
