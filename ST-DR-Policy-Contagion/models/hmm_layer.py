import numpy as np
from hmmlearn import hmm

class HMMLayer:
    """
    Hidden Markov Model (HMM) for Latent Regime Detection.
    Identifies non-stationary states in the economic business cycle.
    """
    def __init__(self, n_states=3, covariance_type="full"):
        self.model = hmm.GaussianHMM(n_components=n_states, 
                                     covariance_type=covariance_type, 
                                     n_iter=1000)

    def fit_regimes(self, series_data):
        """
        series_data: (T, N) or (T, Dim) observation sequence
        """
        # Reshape for hmmlearn (n_samples, n_features)
        if series_data.ndim == 1:
            series_data = series_data.reshape(-1, 1)
            
        self.model.fit(series_data)
        regimes = self.model.predict(series_data)
        return regimes

    def get_transition_probs(self):
        return self.model.transmat_

    def predict_state_proba(self, series_data):
        """Returns the posterior probability of each state."""
        return self.model.predict_proba(series_data)