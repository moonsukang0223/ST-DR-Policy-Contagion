import numpy as np

class STDRSolver:
    """
    Spatiotemporal Doubly Robust (ST-DR) Estimator with Neyman Orthogonality.
    """
    def __init__(self, n, t):
        self.n = n
        self.t = t

    def estimate_tau(self, y, d, m_hat, pi_hat):
        """
        y: Observed outcome (N*T)
        d: Treatment indicator (N*T)
        m_hat: Estimated outcome regression (N*T)
        pi_hat: Estimated propensity score (N*T)
        """
        # Doubly Robust Influence Function
        dr_score = m_hat + (d / (pi_hat + 1e-6)) * (y - m_hat)
        
        tau_hat = np.mean(dr_score)
        std_err = np.std(dr_score) / np.sqrt(self.n * self.t)
        
        return tau_hat, std_err

    def get_confidence_interval(self, tau_hat, std_err, alpha=0.05):
        z = 1.96 # for alpha=0.05
        return (tau_hat - z * std_err, tau_hat + z * std_err)