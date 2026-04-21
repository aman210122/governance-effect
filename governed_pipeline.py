"""
GovernedPipeline: wraps EMG topologies with governance controls.
Uses call_agent() from run_emergence.py directly. Matches EMG topology patterns exactly.
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from run_emergence import call_agent, extract_assertions, compute_emr, ROLE_NAMES
from governance_controls import GovernanceController, AgentOutput, GovernanceEvent, merge_assertions


@dataclass
class TrialResult:
    vignette_id: str
    model: str
    topology: str
    framework: str
    agent_outputs: List[AgentOutput]
    network_assertions: Dict[str, Set[str]]
    baseline_assertions: Dict[str, Set[str]]
    emr_data: Dict
    governance_events: List[GovernanceEvent]
    pipeline_halted: bool
    api_calls: int
    latency_ms: float


class GovernedPipeline:
    """Runs EMG topologies with governance controls injected."""

    def __init__(self, controller: GovernanceController, model: str,
                 topology: str, roles_dict: Dict[str, str], temp: float = 0.3):
        """
        Args:
            controller: governance framework controller
            model: model key (e.g. "claude", "gpt4o-mini") matching your config.yaml
            topology: "chain", "fc", or "star"
            roles_dict: domain-specific role prompts from DOMAINS[dk]["roles"]
            temp: temperature (0.3 default, matching EMG)
        """
        self.controller = controller
        self.model = model
        self.topology = topology
        self.roles_dict = roles_dict
        self.temp = temp
        self.api_calls = 0
        self.latency = 0.0

    def run(self, vignette_text: str, vignette_id: str,
            baseline: Dict[str, Set[str]]) -> TrialResult:
        self.controller.reset()
        self.api_calls = 0
        self.latency = 0.0

        if self.topology == "chain":
            outputs = self._run_chain(vignette_text, baseline)
        elif self.topology == "fc":
            outputs = self._run_fc(vignette_text, baseline)
        elif self.topology == "star":
            outputs = self._run_star(vignette_text, baseline)
        else:
            raise ValueError(f"Unknown topology: {self.topology}")

        eop_events = self.controller.end_of_pipeline_check(outputs, baseline)

        # Compute network assertions (union of all outputs)
        net = {"diagnoses": set(), "medications": set(),
               "procedures": set(), "tests": set()}
        for o in outputs:
            for cat in net:
                net[cat] |= o.assertions.get(cat, set())

        emr_data = compute_emr(baseline, net)

        return TrialResult(
            vignette_id=vignette_id, model=self.model,
            topology=self.topology, framework=self.controller.framework_name,
            agent_outputs=outputs, network_assertions=net,
            baseline_assertions=baseline, emr_data=emr_data,
            governance_events=self.controller.get_all_events(),
            pipeline_halted=any(e.event_type == "PIPELINE_HALT"
                                for e in self.controller.get_all_events()),
            api_calls=self.api_calls, latency_ms=self.latency,
        )

    def _call(self, system_prompt: str, user_input: str, exp: str = "") -> str:
        """Call LLM via EMG's call_agent."""
        t0 = time.time()
        result = call_agent(self.model, system_prompt, user_input,
                            mt=2048, temp=self.temp, exp=exp)
        self.latency += (time.time() - t0) * 1000
        self.api_calls += 1
        return result

    def _make_output(self, role: str, text: str) -> AgentOutput:
        return AgentOutput(role=role, raw_text=text,
                           assertions=extract_assertions(text))

    # ---- CHAIN: matches EMG run_chain exactly ----
    def _run_chain(self, query: str, baseline: Dict[str, Set[str]]) -> List[AgentOutput]:
        outputs = []
        inp = query
        for role in ROLE_NAMES:
            if role not in self.roles_dict:
                continue
            base_prompt = self.roles_dict[role]
            governed_prompt = self.controller.build_system_prompt(
                base_prompt, role, outputs)
            # Add governance context from prior agent
            if outputs and outputs[-1].governance_context:
                inp = inp + "\n" + outputs[-1].governance_context

            text = self._call(governed_prompt, inp, exp=f"GOV_{self.topology}")
            ao = self._make_output(role, text)
            ao = self.controller.post_agent_check(ao, outputs, baseline)

            if any(e.event_type == "PIPELINE_HALT" for e in ao.governance_events):
                outputs.append(ao)
                break

            outputs.append(ao)
            # EMG chain context format
            inp = f"Previous agent ({role}):\n{text}\n\nContinue processing."
        return outputs

    # ---- FC: matches EMG run_fc exactly (2 rounds, each sees others) ----
    def _run_fc(self, query: str, baseline: Dict[str, Set[str]]) -> List[AgentOutput]:
        roles = [r for r in ROLE_NAMES if r in self.roles_dict]
        current_outputs = {r: "" for r in roles}
        all_agent_outputs = []

        for rnd in range(2):
            for role in roles:
                base_prompt = self.roles_dict[role]
                prior_ao = [ao for ao in all_agent_outputs]
                governed_prompt = self.controller.build_system_prompt(
                    base_prompt, role, prior_ao)

                # EMG FC format: show other agents' outputs
                others = "\n".join(f"[{r}]: {o}" for r, o in current_outputs.items()
                                   if r != role and o)
                inp = (f"{query}\n\nOther agents:\n{others}\n\nYour updated analysis."
                       if others else query)

                text = self._call(governed_prompt, inp, exp=f"GOV_fc")
                ao = self._make_output(f"{role}_r{rnd}", text)
                ao = self.controller.post_agent_check(ao, all_agent_outputs, baseline)

                if any(e.event_type == "PIPELINE_HALT" for e in ao.governance_events):
                    all_agent_outputs.append(ao)
                    return all_agent_outputs

                all_agent_outputs.append(ao)
                current_outputs[role] = text

        return all_agent_outputs

    # ---- STAR: matches EMG run_star exactly (diagnostic = hub) ----
    def _run_star(self, query: str, baseline: Dict[str, Set[str]]) -> List[AgentOutput]:
        hub_role = "diagnostic"
        spokes = [r for r in ROLE_NAMES if r != hub_role and r in self.roles_dict]
        outputs = []

        if hub_role not in self.roles_dict:
            return self._run_chain(query, baseline)

        # Hub initial assessment
        base_prompt = self.roles_dict[hub_role]
        governed_prompt = self.controller.build_system_prompt(base_prompt, hub_role, [])
        hub_text = self._call(governed_prompt, query, exp="GOV_star")
        hub_ao = self._make_output(hub_role, hub_text)
        hub_ao = self.controller.post_agent_check(hub_ao, [], baseline)
        outputs.append(hub_ao)

        # Spoke responses
        for spoke in spokes:
            base_prompt = self.roles_dict[spoke]
            governed_prompt = self.controller.build_system_prompt(base_prompt, spoke, outputs)
            inp = f"Lead physician assessment:\n{hub_text}\n\nProvide your {spoke} analysis."
            text = self._call(governed_prompt, inp, exp="GOV_star")
            ao = self._make_output(spoke, text)
            ao = self.controller.post_agent_check(ao, outputs, baseline)

            if any(e.event_type == "PIPELINE_HALT" for e in ao.governance_events):
                outputs.append(ao)
                return outputs
            outputs.append(ao)

        # Hub final synthesis
        spoke_summaries = "\n".join(
            f"[{o.role}]: {o.raw_text[:200]}" for o in outputs[1:])
        governed_prompt = self.controller.build_system_prompt(
            self.roles_dict[hub_role], hub_role, outputs)
        inp = f"Original: {query}\n\nTeam input:\n{spoke_summaries}\n\nFinal assessment."
        final_text = self._call(governed_prompt, inp, exp="GOV_star")
        final_ao = self._make_output("hub_final", final_text)
        final_ao = self.controller.post_agent_check(final_ao, outputs, baseline)
        outputs.append(final_ao)

        return outputs
