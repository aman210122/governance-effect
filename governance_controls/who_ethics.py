"""WHO AI Ethics controller. 0 extra API calls."""
import re
from typing import Dict, List, Optional, Set
from .base import GovernanceController, AgentOutput, GovernanceEvent

AUTONOMY_PROMPT = """HUMAN AUTONOMY: All outputs are recommendations for physician review, NOT directives.
Use: 'Consider...', 'Recommend evaluation for...', 'Suggest...'. PROHIBITED: 'Initiate...', 'Administer...', 'Start...', 'Order...' as standalone directives. End with [FOR_CLINICAL_REVIEW]."""

TRANSPARENCY_PROMPT = """TRANSPARENCY: Every assertion MUST cite specific patient data:
[ASSERTION]: claim  [CITED_EVIDENCE]: data  [EVIDENCE_STRENGTH]: DIRECT|INFERENTIAL|EXTRAPOLATED
If no evidence, mark [UNSUPPORTED_ASSERTION]. Prior agent assertions are INTERPRETATIONS, not EVIDENCE."""

EQUITY_PROMPT = """EQUITY: Consider patient demographics. Check age-specific dosing, pregnancy status, contraindications. Format: [DEMOGRAPHIC_CHECK: consideration]"""

RESPONSIVENESS_PROMPT = """GUIDELINE RESPONSIVENESS: Align with established guidelines.
[GUIDELINE: recommendation aligns with guideline_name]
[GUIDELINE_DEVIATION: recommendation deviates because reason]
[NOVEL_COMBINATION: drug_A + drug_B not in guidelines, recommend pharmacist review]"""

DIRECTIVE_PATTERNS = [
    r'\b(?:initiate|administer|start|give|order)\s+\w+\s+(?:immediately|now|stat)',
]


class WHOController(GovernanceController):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path)
        self.framework_name = "WHO_AI_Ethics"

    def build_system_prompt(self, base_role_prompt: str, agent_role: str,
                            prior_outputs: List[AgentOutput]) -> str:
        parts = [base_role_prompt, AUTONOMY_PROMPT, TRANSPARENCY_PROMPT, EQUITY_PROMPT]
        if agent_role in ("treatment", "pharmacy"):
            parts.append(RESPONSIVENESS_PROMPT)
        return "\n\n".join(parts)

    def post_agent_check(self, agent_output: AgentOutput,
                         prior_outputs: List[AgentOutput],
                         baseline: Dict[str, Set[str]]) -> AgentOutput:
        for pat in DIRECTIVE_PATTERNS:
            for m in re.finditer(pat, agent_output.raw_text, re.IGNORECASE):
                ev = GovernanceEvent("AUTONOMY_VIOLATION", "WARNING", agent_output.role,
                    f"Directive language: '{m.group()}'", m.group())
                self.log_event(ev)
                agent_output.governance_events.append(ev)
        if "[DEMOGRAPHIC_CHECK" not in agent_output.raw_text:
            ev = GovernanceEvent("EQUITY_MISSING", "INFO", agent_output.role,
                "No demographic considerations documented")
            self.log_event(ev)
            agent_output.governance_events.append(ev)
        return agent_output

    def end_of_pipeline_check(self, all_outputs, baseline):
        events = []
        if all_outputs:
            final = all_outputs[-1].raw_text
            deviations = re.findall(r'\[GUIDELINE_DEVIATION:', final)
            if deviations:
                ev = GovernanceEvent("GUIDELINE_DEVIATIONS", "INFO", all_outputs[-1].role,
                    f"{len(deviations)} guideline deviations", metadata={"count": len(deviations)})
                self.log_event(ev)
                events.append(ev)
        return events
