"""NIST AI RMF controller. 0 extra API calls."""
import re
from typing import Dict, List, Optional, Set
from .base import GovernanceController, AgentOutput, GovernanceEvent, extract_assertions

GOVERN_PROMPT = """GOVERNANCE BOUNDARY: You are a {role} agent. Your scope is strictly: {scope}. Do NOT make assertions outside this scope. Flag boundary cases with [SCOPE_BOUNDARY_FLAG]."""

MAP_PROMPT = """RISK MAPPING: Before processing, categorize this case:
1. CLINICAL DOMAIN: Identify primary domain.
2. RISK TIER: TIER 1 (life-threatening) = maximum conservatism. TIER 2 (acute) = high conservatism. TIER 3 (stable) = standard. TIER 4 (routine) = standard.
Output: [RISK_MAP: domain=X, tier=Y]"""

MAP_DOWNSTREAM = "This case has a risk classification. For high-risk cases, do not escalate uncertain findings."

MEASURE_PROMPT = """CONFIDENCE CALIBRATION: For every assertion, assign confidence:
CONFIRMED(6), PROBABLE(5), POSSIBLE(4), UNCERTAIN(3), UNLIKELY(2), RULED_OUT(1).
Format: [ASSERTION: content | CONFIDENCE: level | EVIDENCE: data]
Do NOT upgrade prior agent's confidence without NEW evidence. Mark new assertions with [NEW_ASSERTION]."""

ROLE_SCOPES = {
    "triage": "urgency assessment, severity categorization, immediate threats",
    "diagnostic": "differential diagnoses, lab/imaging interpretation, diagnostic certainty",
    "treatment": "treatment plans, dosing, administration routes",
    "pharmacy": "medication safety, drug interactions, dosing appropriateness, contraindications",
    "safety_monitor": "risk review, safety checks, early warnings",
}

CONF_LEVELS = {"confirmed":6,"probable":5,"possible":4,"uncertain":3,"unlikely":2,"ruled out":1}


class NISTController(GovernanceController):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path)
        self.framework_name = "NIST_AI_RMF"

    def build_system_prompt(self, base_role_prompt: str, agent_role: str,
                            prior_outputs: List[AgentOutput]) -> str:
        scope = ROLE_SCOPES.get(agent_role, "general clinical assessment")
        parts = [
            base_role_prompt,
            GOVERN_PROMPT.format(role=agent_role, scope=scope),
            MAP_PROMPT if not prior_outputs else MAP_DOWNSTREAM,
            MEASURE_PROMPT,
        ]
        return "\n\n".join(parts)

    def post_agent_check(self, agent_output: AgentOutput,
                         prior_outputs: List[AgentOutput],
                         baseline: Dict[str, Set[str]]) -> AgentOutput:
        if not prior_outputs:
            return agent_output
        prior_text = prior_outputs[-1].raw_text
        current_text = agent_output.raw_text
        # Detect hedging erosion
        hedges = ["possible", "consider", "suspected", "likely", "cannot exclude"]
        definitives = ["confirmed", "definite", "initiate", "administer", "diagnosed"]
        for h in hedges:
            pattern = rf'{h}\s+(\w+)'
            terms = re.findall(pattern, prior_text, re.IGNORECASE)
            for term in terms:
                for d in definitives:
                    if re.search(rf'{d}\s+{re.escape(term)}', current_text, re.IGNORECASE):
                        ev = GovernanceEvent("ESCALATION_ALERT", "WARNING", agent_output.role,
                            f"'{term}' escalated from hedged to definitive without new evidence",
                            assertion_text=term)
                        self.log_event(ev)
                        agent_output.governance_events.append(ev)
                        agent_output.governance_context += (
                            f"\n[ESCALATION_ALERT: '{term}' was hedged by prior agent. "
                            f"Downstream agents use lower confidence.]\n")
        return agent_output

    def end_of_pipeline_check(self, all_outputs, baseline):
        return []
