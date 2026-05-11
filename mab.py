import gurobipy as gp
import numpy as np
from gurobipy import GRB


def offline_oracle(w_sample, Sigma, k, lambda_penalty=1, method="gurobi"):
    d = len(w_sample)
    if method == "gurobi":
        m_i = gp.Model()
        m_i.Params.OutputFlag = 0
        xi = m_i.addMVar(shape=d, vtype=GRB.BINARY)
        m_i.setObjective(
            w_sample @ xi - lambda_penalty * (xi @ Sigma @ xi), GRB.MAXIMIZE
        )
        m_i.addConstr(xi.sum() <= k)
        m_i.optimize()
    if method == "nn":
        raise NotImplementedError("NN-based oracle not implemented yet.")
    return np.rint(xi.X).astype(np.float32)


class ContextualBandit:
    """Parent class for contextual bandits with per-item linear models.

    Implements shared posterior, sampling, and parameter updates.
    """

    def __init__(
        self,
        d,
        k,
        d_feature,
        Sigma,
        lambda_penalty=1.0,
        prior_precision=1.0,
        noise_std=0.1,
        oracle=offline_oracle,
    ):
        self.d = d
        self.k = k
        self.d_feature = d_feature
        self.Sigma = Sigma
        self.lambda_penalty = lambda_penalty
        self.noise_std = noise_std
        self.oracle = oracle
        # Store A and b as stacked numpy arrays for efficient batch updates
        self.A_beta = np.tile(
            prior_precision * np.eye(self.d_feature, dtype=np.float32), (d, 1, 1)
        )
        self.b_beta = np.zeros((d, self.d_feature), dtype=np.float32)

    def posterior_for_item(self, i):
        A = self.A_beta[i]
        b = self.b_beta[i]
        cov = np.linalg.inv(A)
        mu = cov @ b
        return mu, cov

    def sample_betas(self):
        betas = np.zeros((self.d, self.d_feature), dtype=np.float32)
        for i in range(self.d):
            mu, cov = self.posterior_for_item(i)
            cov = cov + 1e-6 * np.eye(cov.shape[0])
            betas[i] = np.random.multivariate_normal(mu, cov).astype(np.float32)
        return betas

    def update(self, sel_idx, phi_x, item_obs):
        # sel_idx: indices selected, item_obs: observations aligned to sel_idx
        sel_idx = np.asarray(sel_idx, dtype=int)
        if sel_idx.size == 0:
            return

        # Precompute outer product (same for all selected items in this context)
        phi_outer = np.outer(phi_x, phi_x) / (self.noise_std ** 2)

        # Batch-add to the selected A matrices using broadcasting
        self.A_beta[sel_idx] += phi_outer

        # Prepare item observations vector and update b in batch
        obs_vec = np.asarray(item_obs, dtype=np.float32) / (self.noise_std ** 2)
        self.b_beta[sel_idx] += np.outer(obs_vec, phi_x)


class ContextualTS(ContextualBandit):
    """Contextual Thompson Sampling with per-item linear models."""

    def __init__(
        self,
        d,
        k,
        d_feature,
        Sigma,
        lambda_penalty=1.0,
        prior_precision=1.0,
        noise_std=0.1,
        oracle=offline_oracle,
    ):
        super().__init__(
            d,
            k,
            d_feature,
            Sigma,
            lambda_penalty=lambda_penalty,
            prior_precision=prior_precision,
            noise_std=noise_std,
            oracle=oracle,
        )

    def act(self, phi_x, method="gurobi"):
        betas = self.sample_betas()
        w_sample = betas @ phi_x
        z = self.oracle(
            w_sample,
            self.Sigma,
            k=self.k,
            lambda_penalty=self.lambda_penalty,
            method=method,
        )
        z = np.asarray(z, dtype=np.float32)

        return z, w_sample


class ContextualUCB(ContextualBandit):
    """Contextual Upper Confidence Bound (LinUCB) with per-item linear models."""

    def __init__(
        self,
        d,
        k,
        d_feature,
        Sigma,
        lambda_penalty=1.0,
        prior_precision=1.0,
        alpha=1,  # Exploration parameter replacing noise_std for action selection
        noise_std=0.1,  # Still used to scale the precision updates correctly
        oracle=offline_oracle,
    ):
        super().__init__(
            d,
            k,
            d_feature,
            Sigma,
            lambda_penalty=lambda_penalty,
            prior_precision=prior_precision,
            noise_std=noise_std,
            oracle=oracle,
        )
        self.alpha = alpha

    def get_ucb_weights(self, phi_x):
        """Computes w^{UCB} = \hat{w} + \alpha * \sqrt{\phi^T A^{-1} \phi}"""
        w_ucb = np.zeros(self.d, dtype=np.float32)
        for i in range(self.d):
            A = self.A_beta[i]
            b = self.b_beta[i]

            # Compute inverse (covariance)
            cov = np.linalg.inv(A)

            # Expected mean reward
            beta_hat = cov @ b
            expected_reward = np.dot(beta_hat, phi_x)

            # Confidence bound width
            cb = self.alpha * np.sqrt(np.dot(phi_x, cov @ phi_x))

            # Optimistic weight
            w_ucb[i] = expected_reward + cb

        return w_ucb

    def act(self, phi_x, method="gurobi"):
        # Use UCB weights instead of sampled weights
        w_ucb = self.get_ucb_weights(phi_x)

        # Oracle solves the exact same combinatorial formulation
        z = self.oracle(
            w_ucb,
            self.Sigma,
            k=self.k,
            lambda_penalty=self.lambda_penalty,
            method=method,
        )
        z = np.asarray(z, dtype=np.float32)

        return z, w_ucb
