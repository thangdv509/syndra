"""Convergence Monitor – tracks fairness metrics and triggers early stopping."""

from __future__ import annotations

from typing import Dict, List

from config import SYNDRAConfig


class ConvergenceMonitor:
    """
    Stops training when:
      (a) DPD ≤ dpd_threshold AND EOD ≤ eod_threshold for `patience` consecutive rounds, OR
      (b) Improvement rate < min_improvement_rate
    """

    def __init__(self, config: SYNDRAConfig):
        self.config = config
        self._history: List[Dict[str, float]] = []
        self._fair_streak: int = 0

    def update(self, metrics: Dict[str, float]) -> None:
        self._history.append(metrics)

        dpd = metrics.get("dpd", 1.0)
        eod = metrics.get("eod", 1.0)
        if dpd <= self.config.dpd_threshold and eod <= self.config.eod_threshold:
            self._fair_streak += 1
        else:
            self._fair_streak = 0

    def should_stop(self) -> bool:
        # Condition (a): fairness achieved for patience consecutive rounds
        if self._fair_streak >= self.config.convergence_patience:
            return True

        # Condition (b): improvement stalled
        if len(self._history) >= 5:
            recent = [h.get("dpd", 1.0) for h in self._history[-5:]]
            improvement = recent[0] - recent[-1]
            if improvement < self.config.min_improvement_rate:
                return True

        return False

    def stop_reason(self) -> str:
        if self._fair_streak >= self.config.convergence_patience:
            return (
                f"fairness thresholds met for {self._fair_streak} consecutive rounds"
            )
        return "improvement rate below minimum threshold"

    def latest_metrics(self) -> Dict[str, float]:
        return self._history[-1] if self._history else {}

    def summary(self) -> str:
        if not self._history:
            return "(no metrics recorded yet)"
        m = self._history[-1]
        return (
            f"DPD={m.get('dpd', float('nan')):.4f}  "
            f"EOD={m.get('eod', float('nan')):.4f}  "
            f"Acc={m.get('accuracy', float('nan')):.4f}  "
            f"AUC={m.get('auc', float('nan')):.4f}  "
            f"[fair_streak={self._fair_streak}]"
        )
