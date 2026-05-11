import os

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Import your local modules
from data import generate_combinatorial_dataset, generate_test_environments
from mab import offline_oracle
from omegaconf import DictConfig
from sklearn.model_selection import KFold
from train import (
    FeatureMapNN,
    train_dynamic_dfl_cross_fitting,
    train_dynamic_feature_map,
)
from valid import evaluate_feature_map_performance


@hydra.main(config_path="conf", config_name="config")
def main(cfg: DictConfig):
    # Restore original working directory so file I/O stays consistent
    os.chdir(hydra.utils.get_original_cwd())

    # ==========================================
    # 1. Global Hyperparameters (from Hydra config)
    # ==========================================
    N_INSTANCES = cfg.experiment.N_INSTANCES  # Offline trajectories
    T_HORIZON = cfg.experiment.T_HORIZON  # Offline time horizon
    N_TEST = cfg.experiment.N_TEST  # Number of test environments
    TEST_HORIZON = cfg.experiment.TEST_HORIZON  # Online test horizon
    K_FOLDS = cfg.experiment.K_FOLDS
    GLOBAL_SEED = cfg.experiment.GLOBAL_SEED

    configs = [tuple(c) for c in cfg.experiment.configs]
    algorithms = list(cfg.experiment.algorithms)
    output_dims = list(cfg.experiment.output_dims)

    all_results = {}

    print("\n🚀 STARTING EXPERIMENTAL PIPELINE")
    print("=" * 60)

    # Main configuration loop
    for d, K in configs:

        # Print current configuration
        print(f"\n--- Running Config: Library Size (d)={d}, Slate (K)={K} ---")

        # ==========================================
        # 2. Generate Environment & Diversity Matrix
        # ==========================================
        np.random.seed(GLOBAL_SEED)
        S_prime = np.random.uniform(0, 1, (d, d))
        S_matrix = S_prime @ S_prime.T
        np.fill_diagonal(S_matrix, 1.0)
        S_matrix = S_matrix / np.max(S_matrix)

        # ==========================================
        # 3. Generate Offline Dataset
        # ==========================================
        print("[1/5] Generating Offline Dataset...")
        offline_dataset = generate_combinatorial_dataset(
            N=N_INSTANCES, T=T_HORIZON, d=d, K=K, random_seed=GLOBAL_SEED
        )

        kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=GLOBAL_SEED)
        fold_indices = list(kf.split(offline_dataset))

        # Sweep over specified output dimensions (allows misspecification experiments)
        for output_dim in output_dims:
            print(f"[2/5] Training 2-Stage MSE Baseline (output_dim={output_dim})...")
            phi_mse_model = train_dynamic_feature_map(
                offline_dataset,
                epochs=cfg.training.phi_mse_epochs,
                output_dim=output_dim,
            )

            print(f"[3/5] Pre-training Out-of-Fold Models (od={output_dim})...")
            for k_fold, (train_idx, val_idx) in enumerate(fold_indices):
                model_filename = f"phi_minus_k_fold_{k_fold+1}.pt"
                D_minus_k = [offline_dataset[i] for i in train_idx]

                phi_minus_k = train_dynamic_feature_map(
                    D_minus_k, epochs=cfg.training.phi_minus_k_epochs, output_dim=output_dim
                )
                torch.save(phi_minus_k.state_dict(), model_filename)

            # ==========================================
            # 5. Train Decision-Focused (DFL) Model
            # ==========================================
            print(f"[4/5] Training Decision-Focused (DFL) Model (od={output_dim})...")

            phi_dfl_model = FeatureMapNN(input_dim=3, output_dim=output_dim)

            # Try warm-start from mse model; if shapes mismatch, skip warm-start
            try:
                phi_dfl_model.load_state_dict(phi_mse_model.state_dict())
            except Exception:
                print("Warm-start failed (shape mismatch); continuing with random init.")

            phi_dfl_model = train_dynamic_dfl_cross_fitting(
                dataset=offline_dataset,
                fold_indices=fold_indices,
                phi_action=phi_dfl_model,
                S_matrix=S_matrix,
                exact_solver_fn=offline_oracle,
                lambda_penalty=1.0,
                LIBRARY_SIZE=d,
                SLATE_SIZE=K,
                dfl_epochs=cfg.training.dfl_epochs,
                lr=cfg.training.lr,
                output_dim=output_dim,
            )

            # ==========================================
            # 6. Generate Test Environments
            # ==========================================
            print("[5/5] Generating Test Environments...")
            test_environments = generate_test_environments(
                N_test=N_TEST, T_steps=TEST_HORIZON, d_items=d, random_seed=GLOBAL_SEED
            )

            # ==========================================
            # 7. Evaluate Online Algorithms & Plot
            # ==========================================
            all_results[(d, K, output_dim)] = {}

            # Evaluate algorithms
            for algo in algorithms:

                mean_oracle, se_oracle = evaluate_feature_map_performance(
                    phi_model=None,
                    test_envs=test_environments,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                mean_mse, se_mse = evaluate_feature_map_performance(
                    phi_model=phi_mse_model,
                    test_envs=test_environments,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                mean_dfl, se_dfl = evaluate_feature_map_performance(
                    phi_model=phi_dfl_model,
                    test_envs=test_environments,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                all_results[(d, K, output_dim)][algo] = {
                    "oracle": (mean_oracle, se_oracle),
                    "mse": (mean_mse, se_mse),
                    "dfl": (mean_dfl, se_dfl),
                }

                # ------------------------------------------
                # Automatically Generate & Save Plots
                # ------------------------------------------
                plt.figure(figsize=(10, 6))
                time_steps = np.arange(TEST_HORIZON)

                plt.plot(
                    time_steps,
                    mean_mse,
                    label="Two-Stage (MSE)",
                    color="#E66100",
                    linewidth=2.5,
                )
                plt.fill_between(
                    time_steps,
                    mean_mse - se_mse,
                    mean_mse + se_mse,
                    color="#E66100",
                    alpha=0.2,
                )

                plt.plot(
                    time_steps,
                    mean_dfl,
                    label="Decision-Focused (DFL)",
                    color="#5D3A9B",
                    linewidth=2.5,
                )
                plt.fill_between(
                    time_steps,
                    mean_dfl - se_dfl,
                    mean_dfl + se_dfl,
                    color="#5D3A9B",
                    alpha=0.2,
                )

                plt.plot(
                    time_steps,
                    mean_oracle,
                    label="Oracle (True Features)",
                    color="#2CA02C",
                    linewidth=2.5,
                    linestyle="--",
                )
                plt.fill_between(
                    time_steps,
                    mean_oracle - se_oracle,
                    mean_oracle + se_oracle,
                    color="#2CA02C",
                    alpha=0.2,
                )

                plt.title(
                    f"Combinatorial {algo} Regret: d={d}, K={K}, od={output_dim}",
                    fontsize=16,
                    fontweight="bold",
                )
                plt.xlabel("Time Step (t)", fontsize=14)
                plt.ylabel("Average Cumulative Regret", fontsize=14)
                plt.legend(fontsize=12, loc="upper left")
                plt.grid(True, linestyle="--", alpha=0.6)
                plt.tight_layout()

                plot_filename = f"results_regret_{algo}_d{d}_k{K}_od{output_dim}.png"
                plt.savefig(plot_filename)
                plt.close()

    # ==========================================
    # 8. Export Final Regrets to CSV
    # ==========================================
    print("\n[6/6] Exporting final regrets to CSV...")
    csv_data = []

    for (d, K, output_dim), algo_results in all_results.items():
        for algo, models in algo_results.items():
            csv_data.append(
                {
                    "Library Size (d)": d,
                    "Slate Size (K)": K,
                    "Output_Dim": output_dim,
                    "Algorithm": algo,
                    "Oracle_Final_Regret": models["oracle"][0][-1],
                    "Oracle_SE": models["oracle"][1][-1],
                    "MSE_Final_Regret": models["mse"][0][-1],
                    "MSE_SE": models["mse"][1][-1],
                    "DFL_Final_Regret": models["dfl"][0][-1],
                    "DFL_SE": models["dfl"][1][-1],
                }
            )

    df_results = pd.DataFrame(csv_data)
    csv_filename = "final_regrets_summary.csv"
    df_results.to_csv(csv_filename, index=False)

    print(f"✅ All experiments completed! Summary saved to {csv_filename}")


if __name__ == "__main__":
    main()
