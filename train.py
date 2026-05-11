import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mab import ContextualTS, offline_oracle
from sklearn.model_selection import KFold

# Assume train_dynamic_feature_map is the training function we finalized previously


class FeatureMapNN(nn.Module):
    def __init__(self, input_dim=3, output_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 4),
            nn.ReLU(),
            nn.Linear(4, 4),
            nn.ReLU(),
            nn.Linear(4, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_dynamic_feature_map(dataset, epochs=100, lr=0.01, l2_reg=1e-3, output_dim=7):
    input_dim = 3  # Based on your B^3 specification

    model = FeatureMapNN(input_dim, output_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        batch_loss = 0.0
        optimizer.zero_grad()

        for trajectory in dataset:
            instance_loss = 0.0

            # 1. Group contexts and rewards by item 'i'
            item_data = {}

            # Loop directly through the trajectory
            for step in trajectory:
                x_t = step["x"]  # Context varies at every time step
                for i, r_i in step["obs"].items():
                    if i not in item_data:
                        item_data[i] = {"x": [], "r": []}
                    item_data[i]["x"].append(x_t)
                    item_data[i]["r"].append(r_i)

            # 2. Compute beta and loss for each item
            for i, data in item_data.items():
                # Convert gathered contexts to a tensor: Shape [N_obs, input_dim]
                X_inputs = torch.tensor(data["x"], dtype=torch.float32)
                Y = torch.tensor(data["r"], dtype=torch.float32).unsqueeze(1)

                # Forward pass for all contexts where item 'i' was chosen
                phi_matrix = model(X_inputs)  # Shape [N_obs, output_dim]

                # DETACH for the inner beta optimization
                X_design = phi_matrix.detach()

                # Inner Ridge Regression
                I = torch.eye(output_dim)
                XTX = torch.matmul(X_design.T, X_design)
                XTY = torch.matmul(X_design.T, Y)

                beta_i_star = torch.matmul(
                    torch.inverse(XTX + l2_reg * I), XTY
                ).squeeze()

                # Outer Loss Computation (using the ATTACHED phi_matrix)
                predicted_rewards = torch.matmul(phi_matrix, beta_i_star)
                true_rewards = Y.squeeze()

                item_loss = torch.sum((true_rewards - predicted_rewards) ** 2)
                instance_loss += item_loss

            batch_loss += instance_loss

        # Average loss over all instances and time steps
        loss = batch_loss / (len(dataset) * len(dataset[0]))
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1} | Avg Loss: {loss.item():.4f}")

    return model


def compute_beta_star(phi_model, trajectory, l2_reg=1e-3):
    """
    Computes beta_i^{n,\star} for a single user trajectory using the frozen feature map.
    Matches the inner optimization of your training loop.
    """
    item_data = {}
    for step in trajectory:
        x_t = step["x"]
        for i, r_i in step["obs"].items():
            if i not in item_data:
                item_data[i] = {"x": [], "r": []}
            item_data[i]["x"].append(x_t)
            item_data[i]["r"].append(r_i)

    beta_stars = {}
    for i, data in item_data.items():
        X_in = torch.tensor(data["x"], dtype=torch.float32)
        Y = torch.tensor(data["r"], dtype=torch.float32).unsqueeze(1)

        phi_matrix = phi_model(X_in)
        output_dim = phi_matrix.shape[1]

        I = torch.eye(output_dim)
        XTX = torch.matmul(phi_matrix.T, phi_matrix)
        XTY = torch.matmul(phi_matrix.T, Y)

        beta_stars[i] = torch.matmul(torch.inverse(XTX + l2_reg * I), XTY).squeeze()

    return beta_stars


def simulate_TS_regret(
    phi_action,
    phi_model,
    trajectory,
    beta_stars,
    S_matrix,
    lambda_penalty=1,
    LIBRARY_SIZE=20,
    SLATE_SIZE=5,
):
    """
    Simulates Regret^T_TS using \hat{w}^n as the underlying true parameter.
    """
    # Initialize your TS Bandit priors here (e.g., Lambda matrix, mu vector)
    bandit = ContextualTS(
        d=LIBRARY_SIZE,
        d_feature=7,  # feature dimension from the trained model
        k=SLATE_SIZE,
        Sigma=S_matrix,
        prior_precision=1.0,
        noise_std=0.1,
        oracle=offline_oracle,
    )
    regret = []
    for step in trajectory:
        x_t = torch.tensor(step["x"], dtype=torch.float32)
        phi_true = (
            phi_model(x_t).detach().numpy()
        )  # This is the true feature used to compute \hat{w}^n
        phi_pred = (
            phi_action(x_t).detach().numpy()
        )  # This is the feature used by the TS policy

        # 1. Compute \hat{w}^n for this specific time step t
        # \hat{w}^n = \varphi_\theta^{(-k)}(x) \beta_i^{n,\star}
        beta_pred = bandit.sample_betas()
        beta_true = np.zeros((LIBRARY_SIZE, 7))
        for i, beta_i in beta_stars.items():
            beta_true[i] = beta_i.detach().numpy()
        w_true = beta_true @ phi_true
        w_pred = beta_pred @ phi_pred

        # 2. Compute the Optimal Slate z^* given \hat{w}^n
        z_star = offline_oracle(w_true, S_matrix, k=SLATE_SIZE, method="gurobi")
        optimal_reward = float(
            w_true @ z_star - lambda_penalty * (z_star.T @ S_matrix @ z_star)
        )

        # 3. Thompson Sampling Decision
        z_ts = offline_oracle(w_pred, S_matrix, k=SLATE_SIZE, method="gurobi")
        sel = z_ts.astype(bool)
        obs = w_true[sel] + np.random.normal(0, 0.1, size=sel.sum())  # Semi-bandit obs
        bandit.update(np.where(z_ts)[0], phi_pred, obs)
        ts_reward = float(w_true @ z_ts - lambda_penalty * (z_ts.T @ S_matrix @ z_ts))
        # 4. Accumulate Regret
        regret.append(optimal_reward - ts_reward)
        # This is the TS posterior mean for beta after the trajectory
    return sum(regret)


def evaluate_cross_fitting(
    dataset,
    phi_action,
    S_matrix,
    lambda_penalty=1.0,
    LIBRARY_SIZE=20,
    SLATE_SIZE=5,
    K_folds=5,
    epochs_per_fold=50,
    retrain_phi=False,
):
    """
    Computes V(theta) using K-Fold Cross Fitting as defined in the mathematical formula.
    """
    N = len(dataset)
    kf = KFold(n_splits=K_folds, shuffle=True, random_state=42)

    V_theta_sum = 0.0

    # Loop over k \in [K]
    for k, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        print(f"--- Cross-Fitting Fold {k+1}/{K_folds} ---")

        # D^{(-k)}: The out-of-fold data used to train the feature map
        D_minus_k = [dataset[i] for i in train_idx]

        # D^{(k)}: The in-fold data used for evaluation
        D_k = [dataset[i] for i in val_idx]
        # try loading phi_minus_k from disk to save time if it exists
        if not retrain_phi:
            try:
                phi_minus_k = FeatureMapNN(input_dim=3, output_dim=7)
                phi_minus_k.load_state_dict(torch.load(f"phi_minus_k_fold_{k+1}.pt"))
                print(f"Loaded pre-trained phi^(-{k+1}) from disk for fold {k+1}.")
            except:
                print(
                    f"No pre-trained model found for fold {k+1}. Training a new phi^(-{k+1})."
                )
                phi_minus_k = train_dynamic_feature_map(
                    D_minus_k, epochs=epochs_per_fold
                )
                torch.save(phi_minus_k.state_dict(), f"phi_minus_k_fold_{k+1}.pt")
                print(f"Trained phi^(-{k+1}) for fold {k+1} and saved to disk.")
        else:
            phi_minus_k = train_dynamic_feature_map(D_minus_k, epochs=epochs_per_fold)
            torch.save(phi_minus_k.state_dict(), f"phi_minus_k_fold_{k+1}.pt")
            print(f"Trained phi^(-{k+1}) for fold {k+1} and saved to disk.")
        phi_minus_k.eval()
        # store or log phi_minus_k if needed for analysis

    #     fold_regret = 0.0

    #     # Loop over n \in D^{(k)}
    #     with torch.no_grad():
    #         for instance in D_k:
    #             # 1. Compute \beta_i^{n,\star} using \varphi_\theta^{(-k)} on D^{(k)}
    #             beta_stars = compute_beta_star(phi_minus_k, instance)

    #             # 2. Compute Regret^T_TS (\varphi_\theta, z^*; \hat{w}^n, S)
    #             regret_n = simulate_TS_regret(
    #                 phi_action,
    #                 phi_minus_k,
    #                 instance,
    #                 beta_stars,
    #                 S_matrix,
    #                 lambda_penalty=lambda_penalty,
    #                 LIBRARY_SIZE=LIBRARY_SIZE,
    #                 SLATE_SIZE=SLATE_SIZE,
    #             )

    #             fold_regret += regret_n

    #     V_theta_sum += fold_regret
    #     print(f"Fold {k+1} Total Regret: {fold_regret:.4f}")

    # # Final V(\theta) aggregation
    # V_theta = V_theta_sum / N
    # print(f"\nFinal Cross-Fitted Policy Value V(\theta): {V_theta:.4f}")

    # return V_theta
    return


class BatchedDifferentiableSolver(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        W_pred_batch,
        S_matrix,
        lambda_penalty,
        SLATE_SIZE,
        exact_solver_fn,
        num_samples=10,
        epsilon=0.1,
    ):
        """
        W_pred_batch: [B, d] The predicted weights for B time steps.
        """
        device = W_pred_batch.device
        B, d = W_pred_batch.shape

        # 1. Sample Noise: [num_samples, B, d]
        xi = torch.randn(num_samples, B, d, device=device)

        # 2. Perturb weights: [num_samples, B, d]
        W_perturbed = W_pred_batch.unsqueeze(0) + epsilon * xi

        Z_samples = torch.zeros_like(W_perturbed)

        for s in range(num_samples):
            for b in range(B):
                # We still must call Gurobi individually, but we wrap it efficiently
                w_np = W_perturbed[s, b].detach().cpu().numpy()
                z_sol = exact_solver_fn(
                    w_np, S_matrix, lambda_penalty=lambda_penalty, k=SLATE_SIZE
                )
                Z_samples[s, b] = torch.tensor(
                    z_sol, device=device, dtype=torch.float32
                )

        # 3. Expected Smoothed Slates: [B, d]
        Z_expected = Z_samples.mean(dim=0)

        ctx.save_for_backward(xi, Z_samples)
        ctx.epsilon = epsilon

        return Z_expected

    @staticmethod
    def backward(ctx, grad_output):
        """
        grad_output: [B, d] The gradient of the Loss w.r.t the output Z_expected.
        """
        xi, Z_samples = ctx.saved_tensors
        epsilon = ctx.epsilon

        # Vector-Jacobian Product across the batch
        # inner_products shape: [num_samples, B, 1]
        inner_products = torch.sum(
            Z_samples * grad_output.unsqueeze(0), dim=-1, keepdim=True
        )

        # grad_W shape: [B, d]
        grad_W = torch.mean(inner_products * xi, dim=0) / epsilon

        return grad_W, None, None, None, None, None, None


def train_dynamic_dfl_cross_fitting(
    dataset,
    fold_indices,
    phi_action,
    S_matrix,
    exact_solver_fn,
    lambda_penalty=0.5,
    LIBRARY_SIZE=20,
    SLATE_SIZE=5,
    dfl_epochs=10,
    lr=1e-3,
    steps_per_gradient=20,
    num_samples=10,
    epsilon=0.1,
    output_dim=None,
):
    """
    Trains phi_action using Decision-Focused Learning via Cross-Fitting.
    Optimized for dynamic contexts using SGD time-step subsampling.
    """
    N = len(dataset)
    optimizer = optim.Adam(phi_action.parameters(), lr=lr)

    # Send S_matrix to tensor once
    S_tensor = torch.tensor(S_matrix, dtype=torch.float32)

    for epoch in range(dfl_epochs):
        epoch_loss = 0.0

        for k, (train_idx, val_idx) in enumerate(fold_indices):
            # ---------------------------------------------------------
            # 1. LOAD THE FROZEN ENVIRONMENT
            # ---------------------------------------------------------
            # Determine the appropriate output dim for the frozen phi_minus_k
            try:
                odim = phi_action.net[-1].out_features
            except Exception:
                odim = output_dim or 7

            phi_minus_k = FeatureMapNN(input_dim=3, output_dim=odim)

            # Prefer loading the out-of-fold model that matches the output dim if present
            od_filename = f"phi_minus_k_fold_{k+1}_od{odim}.pt"
            base_filename = f"phi_minus_k_fold_{k+1}.pt"

            if os.path.exists(od_filename):
                phi_minus_k.load_state_dict(torch.load(od_filename))
                print(f"Loaded pre-trained phi^(-{k+1}) from {od_filename} for fold {k+1}.")
            elif os.path.exists(base_filename):
                try:
                    phi_minus_k.load_state_dict(torch.load(base_filename))
                    print(f"Loaded pre-trained phi^(-{k+1}) from {base_filename} for fold {k+1}.")
                except RuntimeError:
                    # Shape mismatch: training a new matching-dim model instead
                    print(
                        f"Found {base_filename} but shape mismatch with required output dim {odim}; retraining phi^(-{k+1})."
                    )
                    D_minus_k = [dataset[i] for i in train_idx]
                    phi_minus_k = train_dynamic_feature_map(D_minus_k, epochs=10, output_dim=odim)
                    torch.save(phi_minus_k.state_dict(), od_filename)
                    print(f"Trained phi^(-{k+1}) for fold {k+1} and saved to {od_filename}.")
            else:
                # No pre-trained model found: train one and save with od suffix
                print(f"No pre-trained model found for fold {k+1}. Training a new phi^(-{k+1}).")
                D_minus_k = [dataset[i] for i in train_idx]
                phi_minus_k = train_dynamic_feature_map(D_minus_k, epochs=10, output_dim=odim)
                torch.save(phi_minus_k.state_dict(), od_filename)
                print(f"Trained phi^(-{k+1}) for fold {k+1} and saved to {od_filename}.")

            phi_minus_k.eval()
            D_k = [dataset[i] for i in val_idx]

            # ---------------------------------------------------------
            # 2. DFL GRADIENT STEP ON VALIDATION FOLD
            # ---------------------------------------------------------
            phi_action.train()

            for instance in D_k:
                # A. Compute the TRUE parameters (No Gradients)
                with torch.no_grad():
                    beta_true_dict = compute_beta_star(phi_minus_k, instance)

                # B. Compute the PREDICTED parameters (Gradients Enabled)
                # This tracks gradients through the Ridge Regression
                optimizer.zero_grad()
                beta_pred_dict = compute_beta_star(phi_action, instance)

                trajectory_loss = 0.0

                # ---------------------------------------------------------
                # C. Vectorized SGD Subsampling
                # ---------------------------------------------------------
                sampled_steps = random.sample(
                    instance, min(steps_per_gradient, len(instance))
                )

                # Stack contexts into a single matrix: Shape [B, input_dim]
                X_batch = torch.tensor(
                    [step["x"] for step in sampled_steps], dtype=torch.float32
                )
                B = X_batch.shape[0]

                # Stack the dictionaries into parameter matrices: Shape [d, phi_dim]
                Beta_true_mat = torch.stack(
                    [beta_true_dict[i] for i in range(LIBRARY_SIZE)]
                )
                Beta_pred_mat = torch.stack(
                    [beta_pred_dict[i] for i in range(LIBRARY_SIZE)]
                )

                # Forward pass all sampled contexts simultaneously: Shape [B, phi_dim]
                with torch.no_grad():
                    Phi_true_batch = phi_minus_k(X_batch)
                Phi_pred_batch = phi_action(X_batch)

                # Compute all weights for all steps instantly via Matrix Multiplication: Shape [B, d]
                W_true_batch = torch.matmul(Phi_true_batch, Beta_true_mat.T)
                W_pred_batch = torch.matmul(Phi_pred_batch, Beta_pred_mat.T)

                # ---------------------------------------------------------
                # D. The Batched Differentiable Decision
                # ---------------------------------------------------------
                Z_soft_batch = BatchedDifferentiableSolver.apply(
                    W_pred_batch,
                    S_matrix,
                    lambda_penalty,
                    SLATE_SIZE,
                    exact_solver_fn,
                    num_samples,
                    epsilon,  # num_samples, epsilon
                )

                # ---------------------------------------------------------
                # E. The Vectorized Induced Loss Function
                # ---------------------------------------------------------
                S_tensor = torch.tensor(S_matrix, dtype=torch.float32)

                # Calculate linear rewards across the batch: Shape [B]
                linear_rewards = torch.sum(W_true_batch * Z_soft_batch, dim=1)

                # Calculate diversity penalties across the batch: Shape [B]
                # Z_soft_batch @ S_tensor @ Z_soft_batch^T
                SZ = torch.matmul(Z_soft_batch, S_tensor)
                diversity_penalties = lambda_penalty * torch.sum(
                    Z_soft_batch * SZ, dim=1
                )

                # Average loss over the sampled steps
                batch_loss = torch.mean(-(linear_rewards - diversity_penalties))

                # Single clean backpropagation
                batch_loss.backward()
                optimizer.step()

                epoch_loss += batch_loss.item()

        print(
            f"DFL Epoch {epoch+1:>2d}/{dfl_epochs} | Avg Induced Loss: {epoch_loss / N:.4f}"
        )

    return phi_action
