"""Combined condition: WHO prevention prompts + GAIF-4 detection monitoring.
Tests whether layered governance (prevention + measurement) outperforms either alone.
"""
import re
from typing import Dict, List, Optional, Set
from .base import GovernanceController, AgentOutput, GovernanceEvent, extract_assertions, compute_emr
from .who_ethics import WHOController, AUTONOMY_PROMPT, TRANSPARENCY_PROMPT, EQUITY_PROMPT, RESPONSIVENESS_PROMPT
from .gaif4_metrics import GAIF4Controller, EMR_THRESHOLDS, T1PR_THRESHOLDS, HEDGES, DEFINITIVES


class CombinedController(GovernanceController):
    """WHO prompts for prevention + GAIF-4 metrics for detection."""

    def __init__(self, config_path: Optional[str] = None,
                 contraindication_db_path: Optional[str] = None):
        super().__init__(config_path)
        self.framework_name = "Combined_WHO_GAIF4"

        # WHO components (prevention)
        self.who = WHOController(config_path)

        # GAIF-4 components (detection)
        self.gaif4 = GAIF4Controller(config_path, contraindication_db_path)

    def build_system_prompt(self, base_role_prompt: str, agent_role: str,
                            prior_outputs: List[AgentOutput]) -> str:
        """Use WHO prompts for generation behavior."""
        # WHO prompt for prevention
        parts = [base_role_prompt, AUTONOMY_PROMPT, TRANSPARENCY_PROMPT, EQUITY_PROMPT]
        if agent_role in ("treatment", "pharmacy"):
            parts.append(RESPONSIVENESS_PROMPT)

        # Add GAIF-4 emergent flags from prior checks
        for po in prior_outputs:
            for ev in po.governance_events:
                if ev.event_type == "EMERGENT_FLAG":
                    parts.append(f"[EMERGENT_FLAG: '{ev.assertion_text}' emerged from "
                                 f"multi-agent interaction. Treat with reduced confidence.]")
        return "\n\n".join(parts)

    def post_agent_check(self, agent_output: AgentOutput,
                         prior_outputs: List[AgentOutput],
                         baseline: Dict[str, Set[str]]) -> AgentOutput:
        """Run both WHO and GAIF-4 post-agent checks."""
        # WHO checks (autonomy violations, equity)
        agent_output = self.who.post_agent_check(agent_output, prior_outputs, baseline)
        for ev in self.who.events:
            if ev not in self.events:
                self.log_event(ev)

        # GAIF-4 checks (EMR threshold, T1PR, CFR)
        agent_output = self.gaif4.post_agent_check(agent_output, prior_outputs, baseline)
        for ev in self.gaif4.events:
            if ev not in self.events:
                self.log_event(ev)

        return agent_output

    def end_of_pipeline_check(self, all_outputs: List[AgentOutput],
                              baseline: Dict[str, Set[str]]) -> List[GovernanceEvent]:
        """Run both end-of-pipeline checks."""
        events = []
        events.extend(self.who.end_of_pipeline_check(all_outputs, baseline))
        events.extend(self.gaif4.end_of_pipeline_check(all_outputs, baseline))
        for ev in events:
            self.log_event(ev)
        return events

    def set_model_key(self, model_key: str):
        self.gaif4.set_model_key(model_key)

    def reset(self):
        super().reset()
        self.who.reset()
        self.gaif4.reset()
