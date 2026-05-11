import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from data import generate_combinatorial_dataset, generate_test_environments
from mab import offline_oracle
from sklearn.model_selection import KFold
from train import (
    BatchedDifferentiableSolver,
    FeatureMapNN,
    compute_beta_star,
    train_dynamic_feature_map,
)
from valid import evaluate_feature_map_performance


def _copy_partial_state(src_model, dst_model):
    """Copy matching parameters from src to dst; for mismatched final layer, copy overlapping rows."""
    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()

    for k, v in src_sd.items():
        if k not in dst_sd:
            continue
        dest_v = dst_sd[k]
        if v.shape == dest_v.shape:
            dst_sd[k] = v
            continue

        # Handle final linear layer weight/bias partial copy
        if v.ndim == 2 and dest_v.ndim == 2:
            # copy overlapping rows and cols
            min_rows = min(v.shape[0], dest_v.shape[0])
            min_cols = min(v.shape[1], dest_v.shape[1])
            new = dest_v.clone()
            new[:min_rows, :min_cols] = v[:min_rows, :min_cols]
            dst_sd[k] = new
        elif v.ndim == 1 and dest_v.ndim == 1:
            # bias vector
            min_len = min(v.shape[0], dest_v.shape[0])
            new = dest_v.clone()
            new[:min_len] = v[:min_len]
            dst_sd[k] = new

    dst_model.load_state_dict(dst_sd)


def train_dfl_cross_fitting_variant(
    dataset,
    fold_indices,
    phi_action,
    S_matrix,
    exact_solver_fn,
    output_dim=7,
    lambda_penalty=0.5,
    LIBRARY_SIZE=20,
    SLATE_SIZE=5,
    dfl_epochs=5,
    lr=1e-3,
    steps_per_gradient=20,
    num_samples=10,
    epsilon=0.1,
):
    """A lightweight variant of the DFL cross-fitting trainer that respects variable output dims.

    It expects pre-trained phi_minus_k files named `phi_minus_k_fold_{k+1}_od{output_dim}.pt`.
    """
    optimizer = torch.optim.Adam(phi_action.parameters(), lr=lr)
    N = len(dataset)

    for epoch in range(dfl_epochs):
        epoch_loss = 0.0

        for k, (train_idx, val_idx) in enumerate(fold_indices):
            # load matching out-of-fold feature map
            phi_minus_k = FeatureMapNN(input_dim=3, output_dim=output_dim)
            fname = f"phi_minus_k_fold_{k+1}_od{output_dim}.pt"
            if not os.path.exists(fname):
                # fallback: train a small one on the fly
                D_minus_k = [dataset[i] for i in train_idx]
                phi_minus_k = train_dynamic_feature_map(D_minus_k, epochs=20, output_dim=output_dim)
                torch.save(phi_minus_k.state_dict(), fname)
            else:
                phi_minus_k.load_state_dict(torch.load(fname))

            phi_minus_k.eval()
            D_k = [dataset[i] for i in val_idx]

            phi_action.train()
            for instance in D_k:
                with torch.no_grad():
                    beta_true_dict = compute_beta_star(phi_minus_k, instance)

                optimizer.zero_grad()
                beta_pred_dict = compute_beta_star(phi_action, instance)

                sampled_steps = (
                    instance if steps_per_gradient >= len(instance) else __import__("random").sample(instance, steps_per_gradient)
                )

                X_batch = torch.tensor([s["x"] for s in sampled_steps], dtype=torch.float32)
                B = X_batch.shape[0]

                Beta_true_mat = torch.stack([beta_true_dict[i] for i in range(LIBRARY_SIZE)])
                Beta_pred_mat = torch.stack([beta_pred_dict[i] for i in range(LIBRARY_SIZE)])

                with torch.no_grad():
                    Phi_true_batch = phi_minus_k(X_batch)
                Phi_pred_batch = phi_action(X_batch)

                W_true_batch = torch.matmul(Phi_true_batch, Beta_true_mat.T)
                W_pred_batch = torch.matmul(Phi_pred_batch, Beta_pred_mat.T)

                # Use randomized smoothing with exact solver (Gurobi)
                Z_soft_batch = BatchedDifferentiableSolver.apply(
                    W_pred_batch,
                    S_matrix,
                    lambda_penalty,
                    SLATE_SIZE,
                    exact_solver_fn,
                    num_samples,
                    epsilon,
                )

                S_tensor = torch.tensor(S_matrix, dtype=torch.float32)
                linear_rewards = torch.sum(W_true_batch * Z_soft_batch, dim=1)
                SZ = torch.matmul(Z_soft_batch, S_tensor)
                diversity_penalties = lambda_penalty * torch.sum(Z_soft_batch * SZ, dim=1)
                batch_loss = torch.mean(-(linear_rewards - diversity_penalties))

                batch_loss.backward()
                optimizer.step()

                epoch_loss += batch_loss.item()

        print(f"DFL Epoch {epoch+1}/{dfl_epochs} | Avg Induced Loss: {epoch_loss / max(1, N):.4f}")

    return phi_action


def run_misspecification_experiment():
    # Configs and seeds
    N_INSTANCES = 100
    T_HORIZON = 200
    N_TEST = 30
    TEST_HORIZON = 200
    K_FOLDS = 5
    GLOBAL_SEED = 42

    configs = [(20, 5),(20, 10),(40, 5),(40, 10)]  # keep small for quick experiments
    # Try several output dims to simulate misspecification (true phi_dim=7)
    output_dims = [3, 5, 7]
    algorithms = ["TS", "UCB"]

    all_results = []

    for d, K in configs:
        np.random.seed(GLOBAL_SEED)
        S_prime = np.random.uniform(0, 1, (d, d))
        S_matrix = S_prime @ S_prime.T
        np.fill_diagonal(S_matrix, 1.0)
        S_matrix = S_matrix / np.max(S_matrix)

        offline_dataset = generate_combinatorial_dataset(
            N=N_INSTANCES, T=T_HORIZON, d=d, K=K, random_seed=GLOBAL_SEED
        )

        kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=GLOBAL_SEED)
        fold_indices = list(kf.split(offline_dataset))

        for out_dim in output_dims:
            print(f"\n=== Running misspecification experiment: d={d}, K={K}, phi_dim={out_dim} ===")

            # 1) Train MSE baseline
            print("Training MSE baseline...")
            phi_mse = train_dynamic_feature_map(offline_dataset, epochs=50, output_dim=out_dim)

            # 2) Pretrain folds and save with suffix containing output dim
            for k_fold, (train_idx, val_idx) in enumerate(fold_indices):
                fname = f"phi_minus_k_fold_{k_fold+1}_od{out_dim}.pt"
                D_minus_k = [offline_dataset[i] for i in train_idx]
                print(f"Training induced phi for fold {k_fold+1}...")
                phi_minus_k = train_dynamic_feature_map(D_minus_k, epochs=30, output_dim=out_dim)
                torch.save(phi_minus_k.state_dict(), fname)

            # 3) Initialize DFL model and warm-start where possible
            phi_dfl = FeatureMapNN(input_dim=3, output_dim=out_dim)
            try:
                _copy_partial_state(phi_mse, phi_dfl)
                print("Warm-started phi_dfl from MSE model (partial copy).")
            except Exception:
                print("Warm-start failed; using random init for phi_dfl.")

            # 4) Train DFL variant
            phi_dfl = train_dfl_cross_fitting_variant(
                dataset=offline_dataset,
                fold_indices=fold_indices,
                phi_action=phi_dfl,
                S_matrix=S_matrix,
                exact_solver_fn=offline_oracle,
                output_dim=out_dim,
                LIBRARY_SIZE=d,
                SLATE_SIZE=K,
                dfl_epochs=10,
            )

            # 5) Generate test envs and evaluate
            test_envs = generate_test_environments(
                N_test=N_TEST, T_steps=TEST_HORIZON, d_items=d, random_seed=GLOBAL_SEED
            )

            for algo in algorithms:
                mean_oracle, se_oracle = evaluate_feature_map_performance(
                    phi_model=None,
                    test_envs=test_envs,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                mean_mse, se_mse = evaluate_feature_map_performance(
                    phi_model=phi_mse,
                    test_envs=test_envs,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                mean_dfl, se_dfl = evaluate_feature_map_performance(
                    phi_model=phi_dfl,
                    test_envs=test_envs,
                    S_matrix=S_matrix,
                    exact_solver_fn=offline_oracle,
                    lambda_penalty=1.0,
                    SLATE_SIZE=K,
                    mab_method=algo,
                )

                all_results.append(
                    {
                        "d": d,
                        "K": K,
                        "phi_dim": out_dim,
                        "algo": algo,
                        "oracle_mean": mean_oracle,
                        "oracle_se": se_oracle,
                        "mse_mean": mean_mse,
                        "mse_se": se_mse,
                        "dfl_mean": mean_dfl,
                        "dfl_se": se_dfl,
                    }
                )

                # quick plot per-run
                time_steps = np.arange(TEST_HORIZON)
                plt.figure(figsize=(8, 5))
                plt.plot(time_steps, mean_mse, label="MSE", color="#E66100")
                plt.fill_between(time_steps, mean_mse - se_mse, mean_mse + se_mse, alpha=0.2, color="#E66100")
                plt.plot(time_steps, mean_dfl, label="DFL", color="#5D3A9B")
                plt.fill_between(time_steps, mean_dfl - se_dfl, mean_dfl + se_dfl, alpha=0.2, color="#5D3A9B")
                plt.plot(time_steps, mean_oracle, label="Oracle", color="#2CA02C", linestyle="--")
                plt.fill_between(time_steps, mean_oracle - se_oracle, mean_oracle + se_oracle, alpha=0.2, color="#2CA02C")
                plt.title(f"Regret: d={d} K={K} phi_dim={out_dim} algo={algo}")
                plt.xlabel("Time")
                plt.ylabel("Average Cumulative Regret")
                plt.legend()
                plt.tight_layout()
                fname = f"misspec_regret_d{d}_k{K}_od{out_dim}_{algo}.png"
                plt.savefig(fname)
                plt.close()

    # Export CSV
    rows = []
    for r in all_results:
        rows.append(
            {
                "d": r["d"],
                "K": r["K"],
                "phi_dim": r["phi_dim"],
                "algo": r["algo"],
                "MSE_Final": r["mse_mean"][-1],
                "DFL_Final": r["dfl_mean"][-1],
                "Oracle_Final": r["oracle_mean"][-1],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv("misspecification_experiment_results.csv", index=False)


if __name__ == "__main__":
    run_misspecification_experiment()
