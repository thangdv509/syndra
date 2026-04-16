"""Proposer Agent – generates candidate synthetic samples targeting bias-prone subgroups."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

import pandas as pd

from agents.base import BaseAgent
from config import SYNDRAConfig
from utils.data import DataProfile, deserialize_row, serialize_row, validate_row
from utils.llm import LLMClient


class ProposerAgent(BaseAgent):
    """
    Three generation strategies (with configurable mix weights):
      1. bias_targeted       – target subgroups with known fairness violations
      2. boundary_exploration – samples near the decision boundary between groups
      3. underrepresented    – augment intersectional minority subgroups
    """

    STRATEGIES = ["bias_targeted", "boundary_exploration", "underrepresented"]

    def __init__(self, config: SYNDRAConfig, llm: LLMClient):
        super().__init__(config, llm)
        w = config.proposer_weights
        self._weights = [w.bias_targeted, w.boundary_exploration, w.underrepresented_augmentation]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate(
        self,
        df: pd.DataFrame,
        profile: DataProfile,
        memory_context: str,
        k: int,
    ) -> List[Dict[str, Any]]:
        """
        Generate k candidate samples guided by memory_context.
        Returns list of row dicts (already validated against profile).
        """
        # Pick strategy for this batch
        strategy = random.choices(self.STRATEGIES, weights=self._weights, k=1)[0]

        # Identify the primary sensitive attribute
        sensitive_attr = self.config.sensitive_attributes[0]
        subgroup = self._pick_subgroup(profile, strategy, memory_context, sensitive_attr)

        few_shot = profile.get_few_shot_examples(df, n=self.config.few_shot_n, subgroup=subgroup)
        prompt = self._build_prompt(profile, strategy, subgroup, memory_context, few_shot, k)

        messages = [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": prompt},
        ]
        raw = self.llm.complete(messages, temperature=0.85)
        samples = self._parse_samples(raw, profile, k)
        return samples

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _pick_subgroup(
        self,
        profile: DataProfile,
        strategy: str,
        memory_context: str,
        sensitive_attr: str,
    ) -> Optional[Dict[str, Any]]:
        """Return a {col: val} dict describing the targeted subgroup."""
        if strategy == "bias_targeted":
            # Use the minority group of the sensitive attribute
            dist = profile.sensitive_distributions.get(sensitive_attr, {})
            if dist:
                minority = min(dist, key=dist.get)  # type: ignore[arg-type]
                return {sensitive_attr: minority}
        elif strategy == "underrepresented":
            # Intersectional: minority across all sensitive attributes
            subgroup = {}
            for attr in self.config.sensitive_attributes:
                dist = profile.sensitive_distributions.get(attr, {})
                if dist:
                    subgroup[attr] = min(dist, key=dist.get)  # type: ignore[arg-type]
            return subgroup if subgroup else None
        return None  # boundary_exploration has no fixed subgroup

    def _build_prompt(
        self,
        profile: DataProfile,
        strategy: str,
        subgroup: Optional[Dict[str, Any]],
        memory_context: str,
        few_shot: List[str],
        k: int,
    ) -> str:
        sensitive_attr = self.config.sensitive_attributes[0]
        label_col = self.config.label_column

        strategy_desc = {
            "bias_targeted": (
                "Generate samples specifically for underrepresented/disadvantaged subgroups "
                "where the model shows the largest fairness violations."
            ),
            "boundary_exploration": (
                "Generate samples near the decision boundary that belong to different sensitive "
                "groups but share similar non-sensitive features. These help the model learn "
                "fair decision rules."
            ),
            "underrepresented": (
                "Generate samples for intersectional minority subgroups that are rare in the "
                "original data, to improve representation."
            ),
        }[strategy]

        subgroup_desc = (
            f"Target subgroup: {subgroup}" if subgroup else "No fixed subgroup (explore near boundaries)"
        )

        few_shot_block = "\n".join(f"  {i+1}. {ex}" for i, ex in enumerate(few_shot))

        class_dist = ", ".join(f"{k}: {v:.1%}" for k, v in profile.class_distribution.items())
        sensitive_dist = ", ".join(
            f"{k}: {v:.1%}" for k, v in profile.sensitive_distributions.get(sensitive_attr, {}).items()
        )

        return f"""You are generating synthetic tabular training samples to improve model fairness.

{profile.schema_description()}

Label column: {label_col}
Sensitive attribute: {sensitive_attr}
Current class distribution: {class_dist}
Sensitive attribute distribution: {sensitive_dist}

Strategy: {strategy}
{strategy_desc}
{subgroup_desc}

Memory context (known bias patterns to address):
{memory_context or "  (no prior memory – first round)"}

Few-shot examples from the real dataset:
{few_shot_block}

Instructions:
- Generate exactly {k} new synthetic samples
- Each sample must be on its own line in the format: col1=val1 | col2=val2 | ... | {label_col}=y
- Values must respect the schema (ranges and categories shown above)
- Feature combinations must be realistic and logically coherent
- Do NOT include explanations or numbering – only the raw data rows

Generate {k} rows now:"""

    def _parse_samples(
        self,
        raw: str,
        profile: DataProfile,
        k: int,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        lines = [l.strip() for l in raw.strip().split("\n") if l.strip() and "=" in l]

        for line in lines:
            # Strip markdown artifacts like "1. " or "- "
            line = line.lstrip("0123456789.-) ").strip()
            row = deserialize_row(line, profile)
            if row:
                valid, score = validate_row(row, profile)
                if valid:
                    row["_strategy"] = "proposer"
                    row["_plausibility"] = score
                    results.append(row)
            if len(results) >= k:
                break

        return results
