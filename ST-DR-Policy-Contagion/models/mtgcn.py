import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.egs_reg import EGSRegularizer

class MTGCN(nn.Module):
    """
    Multi-Task Graph Convolutional Network (MTGCN) with Spectral Filtering.
    Estimates both Outcome Regression (m) and Propensity Scores (pi).
    """
    def __init__(self, n_features, n_hidden, lambda_egs=0.01):
        super(MTGCN, self).__init__()
        self.egs_reg = EGSRegularizer(lambda1=lambda_egs, lambda2=lambda_egs)
        
        # Spectral Graph Convolution Layer
        self.gc1 = nn.Linear(n_features, n_hidden)
        
        # Multi-task heads
        self.outcome_head = nn.Linear(n_hidden, 1)    # Outcome regression (m)
        self.propensity_head = nn.Linear(n_hidden, 1) # Propensity score (pi)

    def forward(self, x, adj_normalized):
        """
        x: (N, P) features
        adj_normalized: (N, N) normalized Laplacian
        """
        # Spectral Filtering
        support = torch.mm(adj_normalized, x)
        hidden = F.relu(self.gc1(support))
        
        # Multi-task outputs
        m_hat = self.outcome_head(hidden)
        pi_hat = torch.sigmoid(self.propensity_head(hidden))
        
        # Compute EGS penalty for the hidden embeddings to ensure B-robustness
        spectral_penalty = self.egs_reg(hidden)
        
        return m_hat, pi_hat, spectral_penalty

    def estimate_nuisances(self, features, adj):
        """
        High-level wrapper for inference to return nuisance parameters.
        """
        self.eval()
        with torch.no_grad():
            # Convert numpy to torch if necessary
            m_hat, pi_hat, _ = self.forward(features, adj)
        return m_hat.numpy().flatten(), pi_hat.numpy().flatten()