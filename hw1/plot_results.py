from pathlib import Path
from dataclasses import dataclass
from typing import Literal, TypeAlias

import pandas as pd
import matplotlib.pyplot as plt
import tyro
import wandb

PolicyType: TypeAlias = Literal["mse", "flow"]
PLOTDIR_PREFIX = "results"

@dataclass
class Config:
    policy_type: PolicyType = "mse"
    entity: str = "taeik-hongik-university"
    project: str = "hw1-imitation"
    run_id: str = "pava88u8"

def make_plot(config: Config) -> None:
    if config.policy_type not in ("mse", "flow"):
        raise ValueError("policy_type must be 'mse' or 'flow'.")

    # 1. Retrieve W&B run
    api = wandb.Api()
    run = api.run(
        f"{config.entity}/{config.project}/{config.run_id}"
    )

    # 2. Verify policy type
    run_config = dict(run.config)
    actual_policy_type = run_config.get("policy_type")

    if actual_policy_type != config.policy_type:
        raise ValueError(
            f"Requested policy_type is '{config.policy_type}', "
            f"but the selected W&B run uses '{actual_policy_type}'."
        )

    # 3. Retrieve training loss
    loss_history = list(
        run.scan_history(keys=["step", "train/avg_loss"])
    )
    loss_df = pd.DataFrame(loss_history)

    loss_df = loss_df.dropna(
        subset=["step", "train/avg_loss"]
    ).sort_values("step")

    if loss_df.empty:
        raise ValueError("No training loss data found.")

    # 4. Retrieve evaluation reward
    reward_history = list(
        run.scan_history(keys=["step", "eval/mean_reward"])
    )
    reward_df = pd.DataFrame(reward_history)
    reward_df = reward_df.dropna(
        subset=["step", "eval/mean_reward"]
    ).sort_values("step")

    if reward_df.empty:
        raise ValueError("No evaluation reward data found.")

    # 5. Create output directory
    output_dir = Path(PLOTDIR_PREFIX) / config.policy_type
    output_dir.mkdir(parents=True, exist_ok=True)

    # 6. Plot training loss
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(
        loss_df["step"],
        loss_df["train/avg_loss"],
        label="Training Average Loss",
    )
    ax[0].set_xlabel("Training Steps")
    ax[0].set_ylabel("Avg Loss")
    ax[0].set_title(f"{config.policy_type.upper()} Policy - Training Average Loss")
    ax[0].grid(True)
    ax[0].legend()

    # 7. Plot evaluation reward
    ax[1].plot(
        reward_df["step"],
        reward_df["eval/mean_reward"],
        marker="o",
        label="Evaluation Mean Reward",
    )
    ax[1].set_xlabel("Training Steps")
    ax[1].set_ylabel("Mean Reward")
    ax[1].set_title(f"{config.policy_type.upper()} Policy - Evaluation Mean Reward")
    ax[1].grid(True)
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"{config.run_id}_{config.policy_type}_learning_curves.png", dpi=300)

    plt.show()
    plt.close(fig)

    print(f"Graphs saved to: {output_dir}")
    print(f"Loss data points: {len(loss_df)}")
    print(f"Reward data points: {len(reward_df)}")

def main() -> None:
    config = tyro.cli(Config)
    make_plot(config)


if __name__ == "__main__":
    main()