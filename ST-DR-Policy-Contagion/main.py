from models.mtgcn import MTGCN
from utils.egs_reg import EGSRegularizer
from models.st_dr_solver import STDRSolver

def run_policy_inference(adj_matrix, features, treatment, outcome):
    # 1. Initialize MTGCN with EGS Regularization
    model = MTGCN(n_features=500, n_hidden=64)
    egs_loss = EGSRegularizer(lambda1=0.05, lambda2=0.05)
    
    # 2. Nuisance Parameter Estimation (m_hat, pi_hat)
    # [Internal MTGCN + HMM Training logic here]
    m_hat, pi_hat = model.estimate_nuisances(features, adj_matrix)
    
    # 3. Apply Spatiotemporal Doubly Robust Solver
    solver = STDRSolver(n=200, t=40)
    tau, se = solver.estimate_tau(outcome, treatment, m_hat, pi_hat)
    
    print(f"Estimated Policy Effect (Tau): {tau:.4f}")
    print(f"Standard Error: {se:.4f}")
    print(f"95% CI: {solver.get_confidence_interval(tau, se)}")

if __name__ == "__main__":
    # Placeholder for actual data loading
    # run_policy_inference(A, X, D, Y)
    pass