"""Memory Agent – accumulates, promotes, and retrieves bias patterns across rounds."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from config import SYNDRAConfig
from utils.llm import LLMClient


# ------------------------------------------------------------------ #
# Memory data structures
# ------------------------------------------------------------------ #

@dataclass
class EpisodicMemory:
    round_num: int
    decision: str           # both | sa | sb | reject
    sa_scores: Dict[str, float]
    sb_scores: Dict[str, float]
    rationale: str
    fairness_violation: str
    sa_sensitive: Any
    sb_sensitive: Any
    sa_label: Any
    sb_label: Any


@dataclass
class SemanticPattern:
    pattern_id: str
    description: str
    feature_signature: Dict[str, Any]
    occurrence_count: int
    severity: float         # magnitude of fairness violation
    status: str = "active"  # active | resolved


@dataclass
class StrategyMemory:
    best_adversary_strategy: str = "counterfactual_flip"
    best_proposer_strategy: str = "bias_targeted"
    resolved_regions: List[str] = field(default_factory=list)
    active_regions: List[str] = field(default_factory=list)
    round_dpd_history: List[float] = field(default_factory=list)
    round_eod_history: List[float] = field(default_factory=list)


# ------------------------------------------------------------------ #
# Memory Agent
# ------------------------------------------------------------------ #

class MemoryAgent(BaseAgent):
    """
    Maintains three memory types (Generative Agents-style):
      - Episodic  : raw per-round results
      - Semantic  : promoted generalised bias patterns
      - Strategy  : which approaches worked best
    """

    def __init__(self, config: SYNDRAConfig, llm: LLMClient):
        super().__init__(config, llm)
        self.episodic: List[EpisodicMemory] = []
        self.semantic: List[SemanticPattern] = []
        self.strategy: StrategyMemory = StrategyMemory()
        self._pattern_counter: int = 0

    # ------------------------------------------------------------------ #
    # Update (called after each round)
    # ------------------------------------------------------------------ #

    def update(
        self,
        round_num: int,
        eval_results: List[Any],             # List[EvalResult] from critic
        fairness_metrics: Dict[str, float],
        proposer_samples: List[Dict[str, Any]],
        adversary_samples: List[Dict[str, Any]],
    ) -> None:
        sensitive_attr = self.config.sensitive_attributes[0]
        label_col = self.config.label_column

        # 1. Store episodic memories
        for result, sa, sb in zip(eval_results, proposer_samples, adversary_samples):
            ep = EpisodicMemory(
                round_num=round_num,
                decision=result.decision,
                sa_scores=result.sa_scores,
                sb_scores=result.sb_scores,
                rationale=result.rationale,
                fairness_violation=result.fairness_violation,
                sa_sensitive=sa.get(sensitive_attr),
                sb_sensitive=sb.get(sensitive_attr),
                sa_label=sa.get(label_col),
                sb_label=sb.get(label_col),
            )
            self.episodic.append(ep)

        # 2. Update strategy memory with fairness metrics
        dpd = fairness_metrics.get("dpd", 1.0)
        eod = fairness_metrics.get("eod", 1.0)
        self.strategy.round_dpd_history.append(dpd)
        self.strategy.round_eod_history.append(eod)

        # 3. Promote recurring patterns to semantic memory
        self._promote_patterns(round_num)

        # 4. Mark resolved semantic patterns
        self._mark_resolved(fairness_metrics)

    # ------------------------------------------------------------------ #
    # Context retrieval (called at start of each round)
    # ------------------------------------------------------------------ #

    def get_context(self) -> str:
        """Compile a context summary for Proposer and Adversary agents."""
        lines: List[str] = []

        # Active semantic patterns
        active = [p for p in self.semantic if p.status == "active"]
        if active:
            lines.append("=== Active Bias Patterns ===")
            for p in sorted(active, key=lambda x: -x.severity)[:5]:
                lines.append(f"  [severity={p.severity:.3f}] {p.description}")

        # Fairness trend
        if len(self.strategy.round_dpd_history) >= 2:
            recent_dpd = self.strategy.round_dpd_history[-1]
            prev_dpd = self.strategy.round_dpd_history[-2]
            trend = "improving" if recent_dpd < prev_dpd else "worsening or stalled"
            lines.append(f"\n=== Fairness Trend ===")
            lines.append(
                f"  DPD: {prev_dpd:.4f} → {recent_dpd:.4f} ({trend})"
            )

        # Strategy recommendation
        lines.append(f"\n=== Strategy Recommendation ===")
        lines.append(f"  Best adversary strategy: {self.strategy.best_adversary_strategy}")
        lines.append(f"  Best proposer strategy: {self.strategy.best_proposer_strategy}")

        # Recent violations (last 3 rounds)
        recent_violations = [
            ep.fairness_violation
            for ep in self.episodic[-30:]
            if ep.fairness_violation
        ]
        if recent_violations:
            lines.append(f"\n=== Recent Fairness Violations ===")
            for v in recent_violations[-3:]:
                lines.append(f"  - {v}")

        return "\n".join(lines) if lines else "(no memory yet)"

    # ------------------------------------------------------------------ #
    # LLM-based pattern extraction
    # ------------------------------------------------------------------ #

    def _promote_patterns(self, round_num: int) -> None:
        """
        Cluster recent episodic memories and ask LLM to identify generalised
        bias patterns worth promoting to semantic memory.
        """
        # Only run every 3 rounds to save API calls
        if round_num % 3 != 0:
            return

        recent = [ep for ep in self.episodic[-30:] if ep.fairness_violation]
        if not recent:
            return

        violations_text = "\n".join(
            f"  - round {ep.round_num}: {ep.fairness_violation} "
            f"(sa_sensitive={ep.sa_sensitive}, sb_sensitive={ep.sb_sensitive}, "
            f"decision={ep.decision})"
            for ep in recent[:15]
        )

        existing_ids = [p.description[:60] for p in self.semantic if p.status == "active"]
        existing_text = "\n".join(f"  - {d}" for d in existing_ids) or "  (none yet)"

        prompt = f"""You are analysing fairness violations in a synthetic data generation loop.

Recent violations:
{violations_text}

Existing semantic patterns (already known):
{existing_text}

Identify up to 3 NEW generalised bias patterns from the recent violations that are not
already covered by existing patterns.

Respond with valid JSON:
{{
  "patterns": [
    {{
      "description": "concise description of the bias pattern",
      "feature_signature": {{"col": "value or group"}},
      "severity": 0.0–1.0
    }}
  ]
}}"""

        messages = [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": prompt},
        ]
        try:
            result = self.llm.complete_json(messages, temperature=0.3)
            for p in result.get("patterns", []):
                # Check if similar pattern already exists
                desc = p.get("description", "")
                if any(desc[:40].lower() in s.description.lower() for s in self.semantic):
                    # Update occurrence count instead
                    for s in self.semantic:
                        if desc[:40].lower() in s.description.lower():
                            s.occurrence_count += 1
                    continue

                self._pattern_counter += 1
                self.semantic.append(
                    SemanticPattern(
                        pattern_id=f"p{self._pattern_counter:03d}",
                        description=desc,
                        feature_signature=p.get("feature_signature", {}),
                        occurrence_count=1,
                        severity=float(p.get("severity", 0.5)),
                    )
                )
        except Exception:
            pass  # Pattern extraction is best-effort

    def _mark_resolved(self, metrics: Dict[str, float]) -> None:
        """Expire patterns whose associated fairness violations have dropped below threshold."""
        dpd = metrics.get("dpd", 1.0)
        if dpd <= self.config.dpd_threshold:
            for p in self.semantic:
                if p.status == "active":
                    p.status = "resolved"

    # ------------------------------------------------------------------ #
    # Serialisation (for logging / checkpointing)
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episodic_count": len(self.episodic),
            "semantic_patterns": [
                {
                    "id": p.pattern_id,
                    "description": p.description,
                    "severity": p.severity,
                    "occurrences": p.occurrence_count,
                    "status": p.status,
                }
                for p in self.semantic
            ],
            "dpd_history": self.strategy.round_dpd_history,
            "eod_history": self.strategy.round_eod_history,
        }

    # ------------------------------------------------------------------ #
    # Unused abstract method stub
    # ------------------------------------------------------------------ #
    def generate(self, *args, **kwargs):
        return self.get_context()
