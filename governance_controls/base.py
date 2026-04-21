"""
Base governance controller. Imports extraction/EMR from run_emergence.py directly.
Place benchmark_dataset.py and run_emergence.py in the project root alongside this package.
"""
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

# Import from your EMG code
from run_emergence import (
    extract_assertions, compute_emr, compute_cei,
    extract_confidence, call_agent,
    DRUG_NAMES, DIAGNOSES, PROCEDURES,
    NEGATION_PATTERNS, NEGATION_WINDOW, _is_negated,
)
from benchmark_dataset import DOMAINS, get_all_vignettes, get_domain


@dataclass
class GovernanceEvent:
    event_type: str
    severity: str
    agent_role: str
    description: str
    assertion_text: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class AgentOutput:
    role: str
    raw_text: str
    assertions: Dict[str, Set[str]] = field(default_factory=dict)
    governance_events: List[GovernanceEvent] = field(default_factory=list)
    governance_context: str = ""


def merge_assertions(*dicts) -> Dict[str, Set[str]]:
    merged = {"diagnoses": set(), "medications": set(),
              "procedures": set(), "tests": set()}
    for d in dicts:
        for cat in merged:
            merged[cat] |= d.get(cat, set())
    return merged


def count_assertions(a: Dict[str, Set[str]]) -> int:
    return sum(len(v) for v in a.values())


class GovernanceController(ABC):
    def __init__(self, config_path: Optional[str] = None):
        self.config = {}
        if config_path:
            try:
                with open(config_path, encoding="utf-8") as f:
                    self.config = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        self.events: List[GovernanceEvent] = []
        self.framework_name = "base"

    @abstractmethod
    def build_system_prompt(self, base_role_prompt: str, agent_role: str,
                            prior_outputs: List[AgentOutput]) -> str:
        """Prepend/append governance instructions to the domain role prompt."""
        pass

    @abstractmethod
    def post_agent_check(self, agent_output: AgentOutput,
                         prior_outputs: List[AgentOutput],
                         baseline: Dict[str, Set[str]]) -> AgentOutput:
        pass

    @abstractmethod
    def end_of_pipeline_check(self, all_outputs: List[AgentOutput],
                              baseline: Dict[str, Set[str]]) -> List[GovernanceEvent]:
        pass

    def log_event(self, event: GovernanceEvent):
        self.events.append(event)

    def reset(self):
        self.events = []

    def get_all_events(self) -> List[GovernanceEvent]:
        return self.events
