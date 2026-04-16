"""Adversary Agent – causal-aware counterfactual generation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agents.base import BaseAgent
from config import SYNDRAConfig
from utils.data import DataProfile, deserialize_row, serialize_row, validate_row
from utils.llm import LLMClient


class AdversaryAgent(BaseAgent):
    """
    For each Proposer sample sa, creates a counterfactual sb by:
      1. Flipping the sensitive attribute
      2. Propagating through causal descendants (LLM-based or graph-based)
      3. Determining label via dual-verification (LLM + proxy classifier)

    Three strategies (shift across rounds):
      - counterfactual_flip    : core cf generation
      - fairness_stress_test   : expose proxy discrimination
      - intersectional_challenge: compound bias at attribute intersections
    """

    STRATEGIES = ["counterfactual_flip", "fairness_stress_test", "intersectional_challenge"]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate(
        self,
        df: pd.DataFrame,
        profile: DataProfile,
        memory_context: str,
        proposer_samples: List[Dict[str, Any]],
        round_num: int,
        proxy_clf=None,
        preprocessor=None,
    ) -> List[Dict[str, Any]]:
        """
        Generate counterfactual variants for each proposer sample.
        Returns a list of counterfactual row dicts (same order as input).
        """
        strategy = self._pick_strategy(round_num)
        results: List[Dict[str, Any]] = []

        for sa in proposer_samples:
            try:
                sb = self._generate_counterfactual(
                    sa, profile, memory_context, strategy, proxy_clf, preprocessor
                )
            except Exception:
                # Fallback: naive flip
                sb = self._naive_flip(sa, profile)
            results.append(sb)

        return results

    # ------------------------------------------------------------------ #
    # Strategy selection
    # ------------------------------------------------------------------ #

    def _pick_strategy(self, round_num: int) -> str:
        """
        Early rounds: counterfactual_flip (build fairness foundation).
        Later rounds: more intersectional challenges.
        """
        if round_num <= 5:
            weights = [0.7, 0.2, 0.1]
        elif round_num <= 15:
            weights = [0.5, 0.3, 0.2]
        else:
            weights = [0.3, 0.3, 0.4]

        import random
        return random.choices(self.STRATEGIES, weights=weights, k=1)[0]

    # ------------------------------------------------------------------ #
    # Core counterfactual generation
    # ------------------------------------------------------------------ #

    def _generate_counterfactual(
        self,
        sa: Dict[str, Any],
        profile: DataProfile,
        memory_context: str,
        strategy: str,
        proxy_clf=None,
        preprocessor=None,
    ) -> Dict[str, Any]:
        sensitive_attr = self.config.sensitive_attributes[0]
        label_col = self.config.label_column

        # Determine target sensitive attribute value
        current_val = str(sa.get(sensitive_attr, ""))
        target_val = self._flip_sensitive(current_val, profile, sensitive_attr)

        # Get causal descendants
        descendants = self._get_descendants(sensitive_attr)

        # Build prompt
        sa_text = serialize_row({k: v for k, v in sa.items() if not k.startswith("_")})
        prompt = self._build_prompt(
            sa_text, sensitive_attr, current_val, target_val,
            descendants, memory_context, profile, strategy, label_col
        )

        messages = [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": prompt},
        ]

        result = self.llm.complete_json(messages, temperature=0.7)

        # Parse result
        sb_text = result.get("counterfactual", "")
        llm_label = str(result.get("label", "")).strip()
        reasoning = result.get("reasoning", "")

        sb = deserialize_row(sb_text, profile) if sb_text else {}
        if not sb:
            sb = self._naive_flip(sa, profile)

        # Dual-verification of label
        label = self._verify_label(sb, llm_label, proxy_clf, preprocessor, profile, label_col)
        sb[label_col] = label

        # Metadata
        sb["_strategy"] = f"adversary_{strategy}"
        sb["_reasoning"] = reasoning
        sb["_original_sensitive"] = current_val
        sb["_target_sensitive"] = target_val

        return sb

    def _build_prompt(
        self,
        sa_text: str,
        sensitive_attr: str,
        current_val: str,
        target_val: str,
        descendants: List[str],
        memory_context: str,
        profile: DataProfile,
        strategy: str,
        label_col: str,
    ) -> str:
        desc_block = (
            f"Known causal descendants of '{sensitive_attr}': {descendants}"
            if descendants
            else (
                f"No explicit causal graph. Use your knowledge of real-world "
                f"causal relationships to decide which features are causally downstream "
                f"of '{sensitive_attr}'."
            )
        )

        strategy_instructions = {
            "counterfactual_flip": (
                f"Create a counterfactual where {sensitive_attr} changes from "
                f"'{current_val}' to '{target_val}'. Keep all non-descendant features "
                f"IDENTICAL. Update descendant features to realistic values given the new "
                f"sensitive attribute value."
            ),
            "fairness_stress_test": (
                f"Keep {sensitive_attr}='{target_val}' but adjust other features to reveal "
                f"proxy discrimination: find combinations where an unfair model would "
                f"predict differently for different groups despite similar qualifications."
            ),
            "intersectional_challenge": (
                f"Change {sensitive_attr} from '{current_val}' to '{target_val}' AND "
                f"adjust other sensitive attributes to create an intersectional minority "
                f"sample, exposing compound bias."
            ),
        }[strategy]

        schema_brief = "\n".join(
            f"  {cp.describe()}" for cp in profile.columns.values() if cp.name != label_col
        )

        return f"""You are creating a counterfactual variant of this tabular sample for fairness testing.

Original sample (sa):
  {sa_text}

Sensitive attribute: {sensitive_attr}
{desc_block}

Strategy: {strategy_instructions}

Schema (for reference):
{schema_brief}

Memory context (bias patterns to address):
{memory_context or "  (no prior context)"}

Rules:
- Keep NON-descendant features IDENTICAL to the original unless the strategy says otherwise
- Update descendant features to realistic values
- The counterfactual should be statistically plausible
- Determine the correct label ({label_col}) for the counterfactual sample

Respond with valid JSON only:
{{
  "counterfactual": "col1=val1 | col2=val2 | ... (WITHOUT the label column)",
  "label": "0 or 1",
  "changed_features": ["feature1 changed because ...", "..."],
  "reasoning": "brief explanation of label determination"
}}"""

    # ------------------------------------------------------------------ #
    # Label verification
    # ------------------------------------------------------------------ #

    def _verify_label(
        self,
        sb: Dict[str, Any],
        llm_label: str,
        proxy_clf,
        preprocessor,
        profile: DataProfile,
        label_col: str,
    ) -> Any:
        """Dual-verification: use proxy_clf to check LLM label."""
        if proxy_clf is None or preprocessor is None:
            # Trust LLM
            return llm_label if llm_label in ["0", "1"] else "0"

        try:
            row_clean = {k: v for k, v in sb.items() if k in profile.feature_cols}
            row_df = pd.DataFrame([row_clean])
            X = preprocessor.transform(row_df)
            model_label = str(proxy_clf.predict(X)[0])
        except Exception:
            model_label = llm_label

        if llm_label == model_label:
            return llm_label
        # Disagreement: mark as boundary (use LLM label, Critic will adjudicate)
        sb["_label_disagreement"] = True
        return llm_label

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _flip_sensitive(
        self,
        current_val: str,
        profile: DataProfile,
        sensitive_attr: str,
    ) -> str:
        cp = profile.columns.get(sensitive_attr)
        if cp and cp.values:
            others = [str(v) for v in cp.values if str(v) != current_val]
            return others[0] if others else current_val
        return "1" if current_val == "0" else "0"

    def _get_descendants(self, sensitive_attr: str) -> List[str]:
        if self.config.causal_graph:
            return self.config.causal_graph.get(sensitive_attr, [])
        return []

    def _naive_flip(self, sa: Dict[str, Any], profile: DataProfile) -> Dict[str, Any]:
        """Fallback: copy sa and flip the sensitive attribute only."""
        sb = dict(sa)
        sensitive_attr = self.config.sensitive_attributes[0]
        current = str(sa.get(sensitive_attr, ""))
        sb[sensitive_attr] = self._flip_sensitive(current, profile, sensitive_attr)
        sb["_strategy"] = "adversary_naive_flip"
        return sb
