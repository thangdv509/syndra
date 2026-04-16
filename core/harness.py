"""Agent Harness – orchestrates the full SYNDRA debate loop (Algorithm 1 in the paper)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from agents.adversary import AdversaryAgent
from agents.critic import FairnessCriticAgent
from agents.memory import MemoryAgent
from agents.proposer import ProposerAgent
from config import SYNDRAConfig
from core.monitor import ConvergenceMonitor
from fairness.metrics import evaluate_all, fairness_summary
from utils.data import DataProfile, TabularPreprocessor, profile_dataset
from utils.llm import LLMClient


class SYNDRAHarness:
    """
    Registers all agents, runs the debate protocol, and returns an
    augmented DataFrame.

    Usage::

        harness = SYNDRAHarness(config)
        augmented_df = harness.run(train_df)
    """

    def __init__(self, config: SYNDRAConfig):
        self.config = config
        self._llm = LLMClient(
            model=config.model_name,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        # Agent registry
        self._proposer = ProposerAgent(config, self._llm)
        self._adversary = AdversaryAgent(config, self._llm)
        self._critic = FairnessCriticAgent(config, self._llm)
        self._memory = MemoryAgent(config, self._llm)
        self._monitor = ConvergenceMonitor(config)

        # State
        self._proxy_clf: Optional[XGBClassifier] = None
        self._preprocessor: Optional[TabularPreprocessor] = None
        self._profile: Optional[DataProfile] = None

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def run(self, df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Run the full SYNDRA debate loop.

        Args:
            df:      Training DataFrame (will be augmented in-place copy).
            test_df: Optional held-out set for per-round fairness evaluation.

        Returns:
            Augmented DataFrame D_T.
        """
        cfg = self.config
        label_col = cfg.label_column
        sensitive_attr = cfg.sensitive_attributes[0]

        # ── Initialise ──────────────────────────────────────────────────
        augmented = df.copy()
        self._profile = profile_dataset(augmented, label_col, cfg.sensitive_attributes)
        self._preprocessor = TabularPreprocessor()

        self._fit_preprocessor(augmented)
        self._train_proxy(augmented)
        self._critic.fit_novelty_model(augmented, self._profile, self._preprocessor)

        eval_df = test_df if test_df is not None else df

        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "syndra_log.jsonl"

        self._log_round(log_path, 0, augmented, eval_df, {})

        if cfg.verbose:
            print(f"\n{'='*60}")
            print(f"  SYNDRA — {cfg.dataset_name}")
            print(f"  Sensitive: {cfg.sensitive_attributes}  |  Label: {label_col}")
            print(f"  Rounds: {cfg.n_rounds}  |  Batch: {cfg.batch_size}  |  Model: {cfg.model_name}")
            print(f"{'='*60}")

        # ── Debate loop ──────────────────────────────────────────────────
        for t in range(1, cfg.n_rounds + 1):
            if cfg.verbose:
                print(f"\n[Round {t:02d}/{cfg.n_rounds}]  |  Dataset size: {len(augmented)}")

            t_start = time.time()

            # (a) Memory context
            memory_ctx = self._memory.get_context()

            # (b) Proposer
            proposer_samples = self._proposer.generate(
                df=augmented,
                profile=self._profile,
                memory_context=memory_ctx,
                k=cfg.batch_size,
            )
            if cfg.verbose:
                print(f"  Proposer: {len(proposer_samples)} samples generated")

            if not proposer_samples:
                if cfg.verbose:
                    print("  [Warning] Proposer returned no samples – skipping round")
                continue

            # (c) Adversary
            adversary_samples = self._adversary.generate(
                df=augmented,
                profile=self._profile,
                memory_context=memory_ctx,
                proposer_samples=proposer_samples,
                round_num=t,
                proxy_clf=self._proxy_clf,
                preprocessor=self._preprocessor,
            )

            # (d) Validate constraints
            proposer_samples = [self._validate_constraints(s) for s in proposer_samples]
            adversary_samples = [self._validate_constraints(s) for s in adversary_samples]

            # (e) Fairness Critic evaluation
            eval_results = []
            for sa, sb in zip(proposer_samples, adversary_samples):
                result = self._critic.evaluate(
                    sa=sa, sb=sb,
                    profile=self._profile,
                    proxy_clf=self._proxy_clf,
                    preprocessor=self._preprocessor,
                )
                eval_results.append(result)

            # (f) Dataset update
            new_rows: List[Dict[str, Any]] = []
            n_both = n_single = n_reject = 0
            for result in eval_results:
                if result.decision == "both":
                    new_rows.extend(result.accepted_samples)
                    n_both += 1
                elif result.decision in ("sa", "sb"):
                    new_rows.extend(result.accepted_samples)
                    n_single += 1
                else:
                    n_reject += 1

            if new_rows:
                new_df = self._rows_to_df(new_rows, augmented.columns)
                augmented = pd.concat([augmented, new_df], ignore_index=True)
                # Restore label dtype (NaN from synthetic rows promotes int→float,
                # turning "0" into "0.0" and breaking every label-map lookup)
                augmented = self._normalize_label_col(augmented)
                # Re-profile with the larger dataset
                self._profile = profile_dataset(augmented, label_col, cfg.sensitive_attributes)

            if cfg.verbose:
                print(
                    f"  Critic: both={n_both}  single={n_single}  reject={n_reject}  "
                    f"+{len(new_rows)} rows → {len(augmented)} total"
                )

            # (g) Retrain proxy
            self._fit_preprocessor(augmented)
            self._train_proxy(augmented)
            self._critic.fit_novelty_model(augmented, self._profile, self._preprocessor)

            # (h) Evaluate fairness
            metrics = self._evaluate_fairness(augmented, eval_df, sensitive_attr)
            self._monitor.update(metrics)

            # (i) Memory update
            self._memory.update(
                round_num=t,
                eval_results=eval_results,
                fairness_metrics=metrics,
                proposer_samples=proposer_samples,
                adversary_samples=adversary_samples,
            )

            elapsed = time.time() - t_start
            if cfg.verbose:
                print(f"  {self._monitor.summary()}  [{elapsed:.1f}s]")

            # (j) Log
            self._log_round(log_path, t, augmented, eval_df, metrics)

            # (k) Convergence check
            if self._monitor.should_stop():
                if cfg.verbose:
                    print(f"\n  Early stopping: {self._monitor.stop_reason()}")
                break

        if cfg.verbose:
            print(f"\n{'='*60}")
            print(f"  SYNDRA done. Final dataset: {len(augmented)} rows")
            metrics = self._monitor.latest_metrics()
            if metrics:
                print(fairness_summary(metrics))
            print(f"  Log saved to {log_path}")
            print(f"{'='*60}\n")

        # Save augmented dataset
        out_csv = output_dir / f"{cfg.dataset_name}_syndra_augmented.csv"
        augmented.to_csv(out_csv, index=False)

        # Save memory state
        mem_path = output_dir / "memory_state.json"
        mem_path.write_text(json.dumps(self._memory.to_dict(), indent=2))

        return augmented

    # ------------------------------------------------------------------ #
    # Proxy classifier
    # ------------------------------------------------------------------ #

    def _fit_preprocessor(self, df: pd.DataFrame) -> None:
        feature_df = df[self._profile.feature_cols].copy()
        self._preprocessor = TabularPreprocessor()
        self._preprocessor.fit(feature_df)

    def _train_proxy(self, df: pd.DataFrame) -> None:
        label_col = self.config.label_column
        feature_df = df[self._profile.feature_cols].copy()
        X = self._preprocessor.transform(feature_df)

        y_raw = df[label_col].astype(str)
        unique_labels = sorted(y_raw.unique())
        label_map = {v: i for i, v in enumerate(unique_labels)}
        y = y_raw.map(label_map).values

        self._proxy_clf = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            eval_metric="logloss",
            verbosity=0,
        )
        self._proxy_clf.fit(X, y)
        # Store label mapping for inverse transform
        self._proxy_clf._syndra_label_map = {i: v for v, i in label_map.items()}

    # ------------------------------------------------------------------ #
    # Fairness evaluation
    # ------------------------------------------------------------------ #

    def _evaluate_fairness(
        self,
        augmented: pd.DataFrame,
        eval_df: pd.DataFrame,
        sensitive_attr: str,
    ) -> Dict[str, float]:
        if self._proxy_clf is None or self._preprocessor is None:
            return {}
        try:
            label_col = self.config.label_column
            X_eval = self._preprocessor.transform(eval_df[self._profile.feature_cols])
            y_pred_enc = self._proxy_clf.predict(X_eval)

            # Build y_true using the same label_map the proxy was trained with.
            # After _normalize_label_col the training labels are clean ints/strings,
            # so the map keys match what eval_df[label_col].astype(str) produces.
            train_label_map = {
                v: k for k, v in self._proxy_clf._syndra_label_map.items()
            }  # e.g. {"0": 0, "1": 1}
            y_true_series = eval_df[label_col].astype(str).map(train_label_map)
            # Fallback: any unmapped value (e.g. int vs str mismatch) → nearest key
            if y_true_series.isna().any():
                # normalise eval labels the same way training labels were normalised
                def _norm(v):
                    try:
                        return str(int(float(str(v))))
                    except (ValueError, TypeError):
                        return str(v)
                y_true_series = eval_df[label_col].apply(_norm).map(train_label_map)
            y_true_enc = y_true_series.fillna(0).astype(int).values

            return evaluate_all(
                y_true=y_true_enc,
                y_pred=y_pred_enc,
                X_test=eval_df[self._profile.feature_cols],
                sensitive_attr=sensitive_attr,
                clf=self._proxy_clf,
                preprocessor=self._preprocessor,
            )
        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _validate_constraints(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Clip numeric values to observed range; leave categorical values."""
        if self._profile is None:
            return row
        result = dict(row)
        for col, val in row.items():
            if col.startswith("_") or col not in self._profile.columns:
                continue
            cp = self._profile.columns[col]
            if cp.dtype == "numeric":
                try:
                    fv = float(val)
                    result[col] = float(np.clip(fv, cp.min_val, cp.max_val))
                except (ValueError, TypeError):
                    pass
        return result

    def _rows_to_df(
        self,
        rows: List[Dict[str, Any]],
        target_columns: pd.Index,
    ) -> pd.DataFrame:
        """Convert list of row dicts to DataFrame aligned with existing columns."""
        clean_rows = []
        for row in rows:
            clean = {k: v for k, v in row.items() if not k.startswith("_")}
            clean_rows.append(clean)
        new_df = pd.DataFrame(clean_rows)
        # Align columns – add missing with NaN, drop extra
        for col in target_columns:
            if col not in new_df.columns:
                new_df[col] = np.nan
        new_df = new_df[target_columns]
        # Drop rows whose label is missing – they would promote the label column
        # from int to float (NaN-induced) and corrupt every downstream label map.
        label_col = self.config.label_column
        if label_col in new_df.columns:
            new_df = new_df.dropna(subset=[label_col])
        return new_df

    def _normalize_label_col(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prevent int→float promotion caused by NaN rows from synthetic data.
        If ≥90% of labels are parseable as integers, cast the whole column to int
        (dropping any remaining NaN rows).  Otherwise cast to str.
        """
        label_col = self.config.label_column
        if label_col not in df.columns:
            return df
        numeric = pd.to_numeric(df[label_col], errors="coerce")
        if numeric.notna().mean() >= 0.9:
            valid = numeric.notna()
            df = df.loc[valid].copy()
            df[label_col] = numeric.loc[valid].astype(int)
        else:
            df = df.dropna(subset=[label_col]).copy()
            df[label_col] = df[label_col].astype(str)
        return df.reset_index(drop=True)

    def _log_round(
        self,
        path: Path,
        round_num: int,
        augmented: pd.DataFrame,
        eval_df: pd.DataFrame,
        metrics: Dict[str, float],
    ) -> None:
        entry = {
            "round": round_num,
            "dataset_size": len(augmented),
            "metrics": {k: round(v, 6) for k, v in metrics.items() if isinstance(v, float)},
        }
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
