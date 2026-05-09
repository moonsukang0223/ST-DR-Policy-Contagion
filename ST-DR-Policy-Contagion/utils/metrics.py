import numpy as np

class EvaluationMetrics:
    """
    Calculates statistical performance metrics for ST-DR causal estimates.
    """
    @staticmethod
    def calculate_all(true_tau, estimated_tau):
        """
        Returns a dictionary of Bias, MSE, and MAE.
        """
        error = estimated_tau - true_tau
        
        bias = np.mean(error)
        mse = np.mean(error**2)
        mae = np.mean(np.abs(error))
        std_dev = np.std(error)
        
        return {
            "Bias": bias,
            "MSE": mse,
            "MAE": mae,
            "StdDev": std_dev
        }

    @staticmethod
    def print_nature_style_table(results_dict, model_name="ST-DR"):
        """Prints a formatted summary for manuscript preparation."""
        print(f"{'Model':<15} | {'Bias (x10^-2)':<15} | {'MSE (x10^-2)':<15} | {'MAE (x10^-2)':<15}")
        print("-" * 65)
        print(f"{model_name:<15} | {results_dict['Bias']*100:<15.4f} | "
              f"{results_dict['MSE']*100:<15.4f} | {results_dict['MAE']*100:<15.4f}")