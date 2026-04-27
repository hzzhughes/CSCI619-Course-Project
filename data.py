import numpy as np


def generate_combinatorial_dataset(N, T, d, K, d_context=3, random_seed=619):
    """
    N: Number of instances (MAB instances/worlds)
    T: Time horizon per instance
    d: Total number of items in the library
    K: Size of the recommendation slate
    d_context: Dimension of the context vector
    """
    dataset = []

    # Define a true polynomial feature map (e.g., quadratic interaction)
    # This represents the ground truth for our synthetic world
    def true_phi_map(x):
        # Example: [1, x1, x2, x3, x1^2, x2^2, x3^2]
        return np.concatenate(([1], x, x**2))

    phi_dim = len(true_phi_map(np.zeros(d_context)))  # Dimension of the feature space
    np.random.seed(random_seed)  # For reproducibility
    for n in range(N):
        # 1. Generate the 'True' beta for this specific instance (world)
        # beta_i represents user-specific preference parameters
        true_beta = np.random.randn(d, phi_dim)

        trajectory = []
        for t in range(T):
            # 2. Sample random context x from the unit ball/cube B^3
            x_n_t = np.random.uniform(-1, 1, d_context)
            phi_x = true_phi_map(x_n_t)

            # 3. Decision z is sampled uniformly from the set {z in {0,1}^d, ||z||_1 = K}
            # We randomly pick K indices out of d
            selected_indices = np.random.choice(d, K, replace=False)
            z_n_t = np.zeros(d)
            z_n_t[selected_indices] = 1

            # 4. Generate Semi-bandit Observation o_t
            # Reward r_i = phi(x)^T * beta_i + noise
            observations = {}
            for i in selected_indices:
                noise = np.random.normal(0, 0.1)
                r_i = np.dot(phi_x, true_beta[i]) + noise
                observations[i] = r_i

            trajectory.append(
                {
                    "x": x_n_t,
                    "z": z_n_t,
                    "obs": observations,  # Contains {index: reward}
                }
            )

        dataset.append(trajectory)

    return dataset


def generate_test_environments(
    N_test, T_steps, d_items, d_context=3, random_seed=619
):
    """
    Generates N independent MAB instances (worlds) for testing.
    We only store the true parameters and the context sequence.
    """
    np.random.seed(random_seed)

    def true_phi_map(x):
        return np.concatenate(([1], x, x**2))

    phi_dim = len(true_phi_map(np.zeros(d_context)))
    test_envs = []

    for n in range(N_test):
        # The true parameters for this specific test instance
        true_beta = np.random.randn(d_items, phi_dim)

        # The sequence of dynamic contexts the agent will face
        contexts = [np.random.uniform(-1, 1, d_context) for _ in range(T_steps)]

        test_envs.append({"beta": true_beta, "contexts": contexts})

    return test_envs
