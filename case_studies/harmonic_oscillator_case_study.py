# Case Study 1: Harmonic Oscillator
# Demonstrates discovering the Hamiltonian H = 1/2(p^2 + x^2) from position/velocity data

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from typing import Dict, Any

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from hypothesis_generation.symbolic_regression import SymbolicRegressionModel
from simulation_validation.analytic_checks import AnalyticChecksValidator


def load_data(file_path: str) -> pd.DataFrame:
    """Load the harmonic oscillator data from CSV"""
    return pd.DataFrame(pd.read_csv(file_path))


def prepare_data_for_regression(df: pd.DataFrame) -> tuple:
    """Prepare data for symbolic regression
    
    For the harmonic oscillator, we want to discover the Hamiltonian H = 1/2(p^2 + x^2)
    We'll use position and momentum as features (X) and the Hamiltonian as target (y)
    """
    # Extract features (position and momentum) and target (Hamiltonian)
    X = df[['position', 'momentum']].values
    y = df['hamiltonian'].values
    
    return X, y


def discover_hamiltonian(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Discover the Hamiltonian equation using symbolic regression"""
    # Initialize the symbolic regression model with optimized parameters
    model = SymbolicRegressionModel(
        niterations=200,  # Increased iterations for better convergence
        population_size=100,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["cos", "sin", "exp", "sqrt"],
        temp_annealing=0.1,  # Slower annealing for better exploration
        temp_decay=0.99
    )
    
    # Custom loss function to enforce Hamilton's equations
    def custom_loss(y_true, y_pred, model):
        import sympy as sp
        # Enforce Hamilton's equations: dx/dt = ∂H/∂v, dv/dt = -∂H/∂x
        x, v = model.X[:, 0], model.X[:, 1]
        H_sym = model.sympy()
        dH_dx = sp.diff(H_sym, sp.symbols('x'))
        dH_dv = sp.diff(H_sym, sp.symbols('v'))
        dx_dt_pred = sp.lambdify((x, v), dH_dv)(x, v)
        dv_dt_pred = -sp.lambdify((x, v), dH_dx)(x, v)
        mse = np.mean((dx_dt_pred - v)**2 + (dv_dt_pred + x)**2)  # dx/dt=v, dv/dt=-x
        return mse
    
    # Fit the model with custom loss
    variable_names = ['x', 'v']  # position and velocity
    result = model.fit(X, y, 
                      variable_names=variable_names,
                      loss_function=custom_loss)
    
    return result


def validate_hamiltonian(equation_str: str) -> Dict[str, Any]:
    """Validate the discovered Hamiltonian against known physics"""
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    # Convert equation string to SymPy expression
    x, p = sp.symbols('x p')
    try:
        # Parse the equation string into a SymPy expression
        equation = sp.sympify(equation_str)
        
        # Check if the equation conserves energy
        energy_conservation = validator.verify_conservation_law(equation, 'energy')
        
        # Calculate similarity to ground truth (H = 1/2(p^2 + x^2))
        ground_truth = 0.5 * (p**2 + x**2)
        
        # Simplify both expressions for comparison
        discovered_simplified = sp.simplify(equation)
        ground_truth_simplified = sp.simplify(ground_truth)
        
        # Check if the expressions are mathematically equivalent
        is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
        
        # If not exactly equivalent, calculate a similarity score
        if is_equivalent:
            similarity = 1.0  # 100% match
        else:
            # Generate test points to compare function values
            test_points = 1000
            x_vals = np.linspace(-2, 2, test_points)
            p_vals = np.linspace(-2, 2, test_points)
            
            # Evaluate both expressions at test points
            discovered_func = sp.lambdify((x, p), discovered_simplified, 'numpy')
            ground_truth_func = sp.lambdify((x, p), ground_truth_simplified, 'numpy')
            
            # Calculate values on a grid
            X, P = np.meshgrid(x_vals, p_vals)
            discovered_values = discovered_func(X, P)
            ground_truth_values = ground_truth_func(X, P)
            
            # Calculate normalized RMSE as a similarity measure
            rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
            max_val = np.max(np.abs(ground_truth_values))
            normalized_rmse = rmse / max_val
            similarity = 1.0 - normalized_rmse
            
            # Clip to 0-1 range
            similarity = max(0.0, min(1.0, similarity))
        
        return {
            "status": "success",
            "equivalent": is_equivalent,
            "similarity": similarity,
            "similarity_percentage": f"{similarity * 100:.1f}%",
            "energy_conservation": energy_conservation,
            "ground_truth": str(ground_truth),
            "discovered": str(discovered_simplified)
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(df: pd.DataFrame, equation_str: str, validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the Hamiltonian discovery"""
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot position and momentum
    axs[0, 0].plot(df['time'], df['position'], label='Position (x)')
    axs[0, 0].plot(df['time'], df['momentum'], label='Momentum (p)')
    axs[0, 0].set_xlabel('Time')
    axs[0, 0].set_ylabel('Value')
    axs[0, 0].set_title('Position and Momentum vs Time')
    axs[0, 0].legend()
    
    # Plot phase space
    axs[0, 1].plot(df['position'], df['momentum'])
    axs[0, 1].set_xlabel('Position (x)')
    axs[0, 1].set_ylabel('Momentum (p)')
    axs[0, 1].set_title('Phase Space')
    
    # Plot actual vs predicted Hamiltonian
    if validation_results["status"] == "success":
        # Create a function from the discovered equation
        x, p = sp.symbols('x p')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((x, p), discovered_expr, 'numpy')
        
        # Calculate predicted Hamiltonian
        predicted_hamiltonian = discovered_func(df['position'].values, df['momentum'].values)
        
        axs[1, 0].plot(df['time'], df['hamiltonian'], label='Actual')
        axs[1, 0].plot(df['time'], predicted_hamiltonian, label='Predicted', linestyle='--')
        axs[1, 0].set_xlabel('Time')
        axs[1, 0].set_ylabel('Hamiltonian')
        axs[1, 0].set_title('Actual vs Predicted Hamiltonian')
        axs[1, 0].legend()
    
    # Display the discovered equation and validation results
    axs[1, 1].axis('off')
    result_text = [
        f"Discovered Hamiltonian: {equation_str}",
        f"Ground Truth: {validation_results.get('ground_truth', 'N/A')}",
        f"Similarity: {validation_results.get('similarity_percentage', 'N/A')}",
        f"Mathematically Equivalent: {validation_results.get('equivalent', 'N/A')}",
        f"Energy Conservation: {validation_results.get('energy_conservation', {}).get('conserved', 'N/A')}"
    ]
    axs[1, 1].text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Create case_studies directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    
    # Path to the harmonic oscillator data
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated', 'harmonic_oscillator.csv'
    )
    
    # Load the data
    print("Loading harmonic oscillator data...")
    df = load_data(data_path)
    
    # Prepare data for regression
    print("Preparing data for symbolic regression...")
    X, y = prepare_data_for_regression(df)
    
    # Discover the Hamiltonian equation
    print("Discovering Hamiltonian equation using symbolic regression...")
    result = discover_hamiltonian(X, y)
    
    if result["status"] == "success":
        # Get the best equation
        best_equation = result.get("best_equation", {})
        
        # Check if best_equation is empty or doesn't have required keys
        if not best_equation:
            print("\nNo valid equation was discovered. The symbolic regression model returned an empty result.")
            print("This could be due to insufficient iterations, data quality issues, or PySR limitations.")
            return
            
        # Check if the required keys exist in the best_equation dictionary
        if "expression" not in best_equation:
            print(f"\nThe discovered equation is missing the 'expression' key.")
            print(f"Available keys: {', '.join(best_equation.keys())}")
            print("This could be due to an issue with the PySR library or the symbolic regression process.")
            return
            
        equation_str = best_equation["expression"]
        print(f"\nDiscovered Hamiltonian: {equation_str}")
        
        # Safely access other keys with fallback values
        print(f"Latex form: {best_equation.get('latex', 'N/A')}")
        print(f"Complexity: {best_equation.get('complexity', 'N/A')}")
        print(f"Loss: {best_equation.get('loss', 'N/A')}")
        
        # Validate the discovered equation
        print("\nValidating discovered Hamiltonian...")
        validation_results = validate_hamiltonian(equation_str)
        
        if validation_results["status"] == "success":
            print(f"Ground Truth: {validation_results['ground_truth']}")
            print(f"Discovered: {validation_results['discovered']}")
            print(f"Similarity: {validation_results['similarity_percentage']}")
            print(f"Mathematically Equivalent: {validation_results['equivalent']}")
            
            # Visualize the results
            print("\nVisualizing results...")
            fig = visualize_results(df, equation_str, validation_results)
            
            # Save the visualization
            output_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'harmonic_oscillator_results.png'
            )
            plt.savefig(output_path)
            print(f"Results visualization saved to {output_path}")
            
            # Show the plot
            plt.show()
        else:
            print(f"Validation error: {validation_results['message']}")
    else:
        print(f"Discovery error: {result['message']}")


if __name__ == "__main__":
    main()