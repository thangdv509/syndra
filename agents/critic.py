"""Fairness Critic Agent – evaluates (sa, sb) pairs on 5 dimensions."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from agents.base import BaseAgent
from config import SYNDRAConfig, CriticWeights
from utils.data import DataProfile, serialize_row, validate_row
from utils.llm import LLMClient


DECISION_BOTH = "both"
DECISION_SA = "sa"
DECISION_SB = "sb"
DECISION_REJECT = "reject"


class EvalResult:
    __slots__ = [
        "sa", "sb",
        "sa_scores", "sb_scores",
        "sa_composite", "sb_composite",
        "decision", "rationale",
        "fairness_violation",
    ]

    def __init__(
        self,
        sa: Dict[str, Any],
        sb: Dict[str, Any],
        sa_scores: Dict[str, float],
        sb_scores: Dict[str, float],
        decision: str,
        rationale: str,
        fairness_violation: str = "",
    ):
        self.sa = sa
        self.sb = sb
        self.sa_scores = sa_scores
        self.sb_scores = sb_scores
        self.decision = decision
        self.rationale = rationale
        self.fairness_violation = fairness_violation

        w: CriticWeights = CriticWeights()  # default weights; overridden below
        self.sa_composite = self._composite(sa_scores, w)
        self.sb_composite = self._composite(sb_scores, w)

    @staticmethod
    def _composite(scores: Dict[str, float], w: CriticWeights) -> float:
        return (
            w.plausibility * scores.get("plausibility", 0.5)
            + w.coherence * scores.get("coherence", 0.5)
            + w.fairness * scores.get("fairness", 0.5)
            + w.novelty * scores.get("novelty", 0.5)
            + w.utility * scores.get("utility", 0.5)
        )

    @property
    def winner(self) -> Optional[Dict[str, Any]]:
        if self.decision == DECISION_SA:
            return self.sa
        if self.decision == DECISION_SB:
            return self.sb
        return None

    @property
    def accepted_samples(self) -> List[Dict[str, Any]]:
        if self.decision == DECISION_BOTH:
            return [self.sa, self.sb]
        if self.winner:
            return [self.winner]
        return []


class FairnessCriticAgent(BaseAgent):
    """
    Scores each (sa, sb) pair and decides:
      - "both"   – valid CF pair; add both to dataset
      - "sa"     – only proposer sample accepted
      - "sb"     – only adversary counterfactual accepted
      - "reject" – neither sample passes quality threshold
    """

    def __init__(self, config: SYNDRAConfig, llm: LLMClient):
        super().__init__(config, llm)
        self._knn: Optional[NearestNeighbors] = None
        self._knn_max_dist: float = 1.0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def fit_novelty_model(self, df: pd.DataFrame, profile: DataProfile, preprocessor):
        """Pre-fit the k-NN model used for novelty scoring."""
        try:
            feature_df = df[profile.feature_cols].copy()
            X = preprocessor.transform(feature_df)
            self._knn = NearestNeighbors(n_neighbors=1, metric="euclidean")
            self._knn.fit(X)
            # Estimate max distance for normalisation
            sample_idx = np.random.choice(len(X), min(200, len(X)), replace=False)
            dists, _ = self._knn.kneighbors(X[sample_idx])
            self._knn_max_dist = float(np.percentile(dists, 95)) or 1.0
        except Exception:
            self._knn = None

    def evaluate(
        self,
        sa: Dict[str, Any],
        sb: Dict[str, Any],
        profile: DataProfile,
        proxy_clf=None,
        preprocessor=None,
    ) -> EvalResult:
        """Evaluate one (sa, sb) pair and return an EvalResult."""
        w = self.config.critic_weights

        # 1. Statistical plausibility (no LLM)
        _, sa_plaus = validate_row(sa, profile)
        _, sb_plaus = validate_row(sb, profile)

        # 2. Novelty (no LLM)
        sa_novelty = self._novelty_score(sa, profile, preprocessor)
        sb_novelty = self._novelty_score(sb, profile, preprocessor)

        # 3. Utility (proxy clf entropy)
        sa_utility = self._utility_score(sa, profile, proxy_clf, preprocessor)
        sb_utility = self._utility_score(sb, profile, proxy_clf, preprocessor)

        # 4. LLM: coherence + counterfactual fairness
        llm_result = self._llm_evaluate(sa, sb, profile)

        sa_scores = {
            "plausibility": sa_plaus,
            "coherence": llm_result.get("sa_coherence", 0.5),
            "fairness": llm_result.get("sa_fairness", 0.5),
            "novelty": sa_novelty,
            "utility": sa_utility,
        }
        sb_scores = {
            "plausibility": sb_plaus,
            "coherence": llm_result.get("sb_coherence", 0.5),
            "fairness": llm_result.get("sb_fairness", 0.5),
            "novelty": sb_novelty,
            "utility": sb_utility,
        }

        sa_q = self._composite(sa_scores, w)
        sb_q = self._composite(sb_scores, w)

        # Decision logic (paper §3.3.3)
        is_cf_pair = llm_result.get("is_cf_pair", False)
        thresh = self.config.quality_threshold

        if is_cf_pair and sa_q >= thresh and sb_q >= thresh:
            decision = DECISION_BOTH
        elif sa_q >= thresh and sb_q >= thresh:
            decision = DECISION_BOTH
        elif sa_q >= thresh:
            decision = DECISION_SA
        elif sb_q >= thresh:
            decision = DECISION_SB
        else:
            decision = DECISION_REJECT

        result = EvalResult(
            sa=sa, sb=sb,
            sa_scores=sa_scores, sb_scores=sb_scores,
            decision=decision,
            rationale=llm_result.get("rationale", ""),
            fairness_violation=llm_result.get("fairness_violation", ""),
        )
        return result

    # ------------------------------------------------------------------ #
    # LLM evaluation
    # ------------------------------------------------------------------ #

    def _llm_evaluate(
        self,
        sa: Dict[str, Any],
        sb: Dict[str, Any],
        profile: DataProfile,
    ) -> Dict[str, Any]:
        sensitive_attr = self.config.sensitive_attributes[0]
        label_col = self.config.label_column

        sa_clean = {k: v for k, v in sa.items() if not k.startswith("_")}
        sb_clean = {k: v for k, v in sb.items() if not k.startswith("_")}

        sa_text = serialize_row(sa_clean)
        sb_text = serialize_row(sb_clean)

        sa_sensitive = sa_clean.get(sensitive_attr, "?")
        sb_sensitive = sb_clean.get(sensitive_attr, "?")
        sa_label = sa_clean.get(label_col, "?")
        sb_label = sb_clean.get(label_col, "?")

        prompt = f"""You are a fairness critic evaluating two synthetic tabular samples.

{profile.schema_description()}

Sensitive attribute: {sensitive_attr}
Label column: {label_col}

Sample A (original):
  {sa_text}
  → {sensitive_attr}={sa_sensitive}, {label_col}={sa_label}

Sample B (counterfactual):
  {sb_text}
  → {sensitive_attr}={sb_sensitive}, {label_col}={sb_label}

Evaluate each sample on these two dimensions (score 0.0–1.0):

1. Feature Coherence: Are the feature combinations logically realistic for the domain?
   (e.g., age=22 with education=Doctorate is incoherent)

2. Counterfactual Fairness: Does the label assignment respect counterfactual fairness?
   - If A and B differ only in {sensitive_attr} (and its causal descendants), their labels
     should be the same UNLESS there is a legitimate causal reason for a difference.
   - A score near 1.0 means the labels are counterfactually fair.
   - A score near 0.0 means there is an unjustified label difference.

Also determine:
- is_cf_pair: true if A and B form a valid counterfactual pair (same non-sensitive features)
- Any fairness violation present

Respond with valid JSON only:
{{
  "sa_coherence": 0.0–1.0,
  "sb_coherence": 0.0–1.0,
  "sa_fairness": 0.0–1.0,
  "sb_fairness": 0.0–1.0,
  "is_cf_pair": true/false,
  "fairness_violation": "description or empty string",
  "rationale": "brief explanation"
}}"""

        messages = [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": prompt},
        ]
        try:
            return self.llm.complete_json(messages, temperature=0.3)
        except Exception:
            return {
                "sa_coherence": 0.5, "sb_coherence": 0.5,
                "sa_fairness": 0.5, "sb_fairness": 0.5,
                "is_cf_pair": False, "fairness_violation": "", "rationale": "LLM error",
            }

    # ------------------------------------------------------------------ #
    # Statistical scoring (no LLM)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _composite(scores: Dict[str, float], w) -> float:
        return (
            w.plausibility * scores.get("plausibility", 0.5)
            + w.coherence * scores.get("coherence", 0.5)
            + w.fairness * scores.get("fairness", 0.5)
            + w.novelty * scores.get("novelty", 0.5)
            + w.utility * scores.get("utility", 0.5)
        )

    def _novelty_score(
        self,
        row: Dict[str, Any],
        profile: DataProfile,
        preprocessor,
    ) -> float:
        if self._knn is None or preprocessor is None:
            return 0.5
        try:
            clean = {k: v for k, v in row.items() if k in profile.feature_cols}
            row_df = pd.DataFrame([clean])
            X = preprocessor.transform(row_df)
            dists, _ = self._knn.kneighbors(X)
            return float(min(dists[0][0] / self._knn_max_dist, 1.0))
        except Exception:
            return 0.5

    def generate(self, *args, **kwargs):
        raise NotImplementedError("Use evaluate() on the Fairness Critic.")

    def _utility_score(
        self,
        row: Dict[str, Any],
        profile: DataProfile,
        proxy_clf,
        preprocessor,
    ) -> float:
        """High entropy near decision boundary → high utility."""
        if proxy_clf is None or preprocessor is None:
            return 0.5
        try:
            clean = {k: v for k, v in row.items() if k in profile.feature_cols}
            row_df = pd.DataFrame([clean])
            X = preprocessor.transform(row_df)
            proba = proxy_clf.predict_proba(X)[0]
            # Normalised entropy (max = log2(n_classes))
            n = len(proba)
            entropy = -sum(p * np.log2(p + 1e-10) for p in proba)
            return float(entropy / np.log2(n)) if n > 1 else 0.5
        except Exception:
            return 0.5
