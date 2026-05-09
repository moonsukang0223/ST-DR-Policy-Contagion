import torch
import torch.nn as nn

class EGSRegularizer(nn.Module):
    """
    Entropy-based Gini-Simpson (EGS) Regularization for spectral smoothing.
    Ensures B-robustness against heavy-tailed shocks.
    """
    def __init__(self, lambda1=0.1, lambda2=0.1):
        super(EGSRegularizer, self).__init__()
        self.lambda1 = lambda1 # Shannon Entropy weight
        self.lambda2 = lambda2 # Gini-Simpson Index weight

    def forward(self, spectral_weights):
        # p_k: normalized eigenvalues of the filtered Laplacian
        pk = torch.softmax(spectral_weights, dim=-1)
        
        # Shannon Entropy
        shannon = -torch.sum(pk * torch.log(pk + 1e-9))
        
        # Gini-Simpson Index
        gini_simpson = 1.0 - torch.sum(pk**2)
        
        # EGS Functional
        return self.lambda1 * shannon + self.lambda2 * gini_simpson