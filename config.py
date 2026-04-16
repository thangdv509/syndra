from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class CriticWeights:
    plausibility: float = 0.15
    coherence: float = 0.15
    fairness: float = 0.35
    novelty: float = 0.15
    utility: float = 0.20


@dataclass
class ProposerWeights:
    bias_targeted: float = 0.4
    boundary_exploration: float = 0.3
    underrepresented_augmentation: float = 0.3


@dataclass
class SYNDRAConfig:
    # Dataset
    dataset_name: str
    sensitive_attributes: List[str]
    label_column: str

    # Fairness
    fairness_definition: str = "counterfactual"   # counterfactual | demographic_parity | equalized_odds
    dpd_threshold: float = 0.05
    eod_threshold: float = 0.05

    # Debate
    n_rounds: int = 20
    batch_size: int = 20           # samples per round (k)

    # Memory
    memory_promote_threshold: int = 3

    # Convergence
    convergence_patience: int = 3
    min_improvement_rate: float = 0.001

    # LLM
    model_name: str = "openai/gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 4096

    # Scoring
    critic_weights: CriticWeights = field(default_factory=CriticWeights)
    proposer_weights: ProposerWeights = field(default_factory=ProposerWeights)
    quality_threshold: float = 0.55

    # Causal graph: {feature: [causal_descendants]}
    causal_graph: Optional[Dict[str, List[str]]] = None

    # Output
    output_dir: str = "output"
    verbose: bool = True
    few_shot_n: int = 5            # examples shown to LLM per call
