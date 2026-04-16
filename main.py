"""
SYNDRA – quickstart entry point.

Run a single experiment or import the harness directly:

    from config import SYNDRAConfig
    from core.harness import SYNDRAHarness

    config = SYNDRAConfig(
        dataset_name="adult",
        sensitive_attributes=["sex"],
        label_column="income",
        model_name="openai/gpt-4o-mini",
        n_rounds=5,
        batch_size=10,
    )
    harness = SYNDRAHarness(config)
    augmented_df = harness.run(train_df, test_df=test_df)
"""

from experiments.run import main

if __name__ == "__main__":
    main()
