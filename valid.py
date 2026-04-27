import numpy as np
import torch
from mab import ContextualTS, ContextualUCB


def evaluate_feature_map_performance(
    phi_model,
    test_envs,
    S_matrix,
    exact_solver_fn,
    lambda_penalty=1,
    SLATE_SIZE=5,
    mab_method="TS",
):
    """
    Runs Contextual TS on all test environments and tracks cumulative regret.
    If phi_model is None, it evaluates the Oracle baseline using true features.
    """
    N_test = len(test_envs)
    T_steps = len(test_envs[0]["contexts"])
    d_items = len(test_envs[0]["beta"])

    all_cumulative_regrets = np.zeros((N_test, T_steps))

    if phi_model is not None:
        phi_model.eval()

    for n, env in enumerate(test_envs):
        true_beta_matrix = env["beta"]
        contexts = env["contexts"]
        
        # ---------------------------------------------------------
        # FIX: Dynamically grab the feature dimension
        # ---------------------------------------------------------
        if phi_model is not None:
            # Uses the bottlenecked dimension from the Neural Network (e.g., 3)
            current_d_feature = phi_model.net[-1].out_features 
        else:
            # Uses the true dimension for the Oracle Baseline (e.g., 7)
            current_d_feature = len(true_beta_matrix[0]) 

        if mab_method == "TS":
            bandit = ContextualTS(
                d=d_items,
                d_feature=current_d_feature, # <--- Injected here
                k=SLATE_SIZE,
                Sigma=S_matrix,
                lambda_penalty=lambda_penalty,
                prior_precision=1.0,
                noise_std=0.1,
                oracle=exact_solver_fn,
            )
        elif mab_method == "UCB":
            bandit = ContextualUCB(
                d=d_items,
                d_feature=current_d_feature, # <--- Injected here
                k=SLATE_SIZE,
                Sigma=S_matrix,
                lambda_penalty=lambda_penalty,
                prior_precision=1.0,
                alpha=1.5,
                noise_std=0.1,
                oracle=exact_solver_fn,
            )

        cumulative_regret = 0.0

        for t in range(T_steps):
            x_t_np = contexts[t]

            # 1. Environment defines the true weights
            true_phi_x = np.concatenate(([1], x_t_np, x_t_np**2))
            w_true = true_beta_matrix @ true_phi_x

            # 2. Agent predicts the latent feature
            if phi_model is not None:
                x_t_tensor = torch.tensor(x_t_np, dtype=torch.float32)
                with torch.no_grad():
                    phi_pred = phi_model(x_t_tensor).numpy()
            else:
                # ORACLE MODE: Agent perfectly knows the true feature space
                phi_pred = true_phi_x

            # 3. Thompson Sampling Decision

            z_ts, w_pred = bandit.act(phi_pred, method="gurobi")

            # 4. Oracle Decision (for regret calculation)
            z_star = exact_solver_fn(
                w_true, S_matrix, lambda_penalty=lambda_penalty, k=SLATE_SIZE
            )

            # 5. Compute Exact Regret
            reward_ts = float(
                w_true @ z_ts - lambda_penalty * (z_ts.T @ S_matrix @ z_ts)
            )
            reward_star = float(
                w_true @ z_star - lambda_penalty * (z_star.T @ S_matrix @ z_star)
            )

            inst_regret = reward_star - reward_ts
            cumulative_regret += inst_regret
            all_cumulative_regrets[n, t] = cumulative_regret

            # 6. Bandit Observes and Updates
            sel = z_ts.astype(bool)
            obs = w_true[sel] + np.random.normal(0, 0.1, size=sel.sum())
            bandit.update(np.where(z_ts)[0], phi_pred, obs)

    mean_regret = np.mean(all_cumulative_regrets, axis=0)
    se_regret = np.std(all_cumulative_regrets, axis=0) / np.sqrt(N_test)

    return mean_regret, se_regret
