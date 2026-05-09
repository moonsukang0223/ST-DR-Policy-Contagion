import numpy as np
import networkx as nx
import os

def generate_st_dr_data(n=200, t=40, p=500, n_states=3):
    """
    Generates synthetic spatiotemporal data replicating the ST-DR paper settings.
    
    Args:
        n (int): Number of units (countries/regions)
        t (int): Observation periods (quarters)
        p (int): Dimension of high-dimensional covariates
        n_states (int): Number of latent economic regimes (HMM states)
    """
    print(f"Generating synthetic data: N={n}, T={t}, P={p}...")

    # 1. Network Generation (Scale-free Global Trade Network)
    # Using Barabasi-Albert model to simulate hub-and-spoke trade architectures
    G = nx.barabasi_albert_graph(n, m=3)
    adj = nx.adjacency_matrix(G).toarray()
    
    # 2. Latent Regime Shifts (Hidden Markov Dynamics)
    # States: 0 (Recession), 1 (Recovery), 2 (Expansion)
    transition_matrix = np.array([
        [0.8, 0.15, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.15, 0.8]
    ])
    states = [np.random.choice(n_states)]
    for _ in range(t-1):
        states.append(np.random.choice(n_states, p=transition_matrix[states[-1]]))
    states = np.array(states) # Shape: (T,)

    # 3. High-dimensional Covariates
    X = np.random.normal(0, 1, (n, t, p))

    # 4. Treatment Assignment (D) and Network Exposure (G_exp)
    # Modeling spillover where a neighbor's treatment affects local status
    D = np.zeros((n, t))
    G_exp = np.zeros((n, t))
    for time in range(t):
        # Propensity Score depends on covariates and the current latent state
        prob_d = 1 / (1 + np.exp(-0.5 * X[:, time, 0] + 0.2 * states[time]))
        D[:, time] = np.random.binomial(1, prob_d)
        
        # Network Exposure (Indirect Effect): Average treatment of neighboring units
        G_exp[:, time] = (adj @ D[:, time]) / (adj.sum(axis=1) + 1e-6)

    # 5. Potential Outcomes (Y) with Non-linear Response
    # Y = baseline(regime) + tau_direct * D + tau_indirect * G + noise
    Y = np.zeros((n, t))
    tau_direct = 0.5
    tau_indirect = 0.8
    
    for time in range(t):
        regime_baseline = states[time] * 1.5 
        # Apply Heavy-tailed noise (t-distribution) to test B-robustness
        error = np.random.standard_t(df=3, size=n) 
        
        Y[:, time] = (regime_baseline + 
                      tau_direct * D[:, time] + 
                      tau_indirect * G_exp[:, time] + 
                      0.3 * X[:, time, 1] + 
                      error)

    # Save data
    if not os.path.exists('data'):
        os.makedirs('data')
    np.savez('data/synthetic_trade_data.npz', 
             adj=adj, X=X, D=D, G_exp=G_exp, Y=Y, states=states)
    print("Synthetic dataset successfully saved to data/synthetic_trade_data.npz")

if __name__ == "__main__":
    generate_st_dr_data()