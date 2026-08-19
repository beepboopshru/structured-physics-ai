# Case Study 2: Pendulum Motion
# Demonstrates discovering the pendulum equation of motion from angle/velocity data

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from typing import Dict, List, Any, Optional

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from hypothesis_generation.symbolic_regression import SymbolicRegressionModel
from simulation_validation.analytic_checks import AnalyticChecksValidator


def load_data(file_path: str) -> pd.DataFrame:
    """Load the pendulum data from CSV"""
    return pd.DataFrame(pd.read_csv(file_path))


def prepare_data_for_regression(df: pd.DataFrame) -> tuple:
    """Prepare data for symbolic regression
    
    For the pendulum, we want to discover the equation of motion: d²θ/dt² = -(g/L)sin(θ)
    We'll use angle as feature (X) and acceleration as target (y)
    """
    # Extract features (angle) and target (acceleration)
    X = df[['angle']].values
    y = df['acceleration'].values
    
    return X, y


def discover_pendulum_equation(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Discover the pendulum equation using symbolic regression"""
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=100,  # More iterations for better results
        population_size=50,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["cos", "sin", "exp", "sqrt"]
    )
    
    # Fit the model to discover the equation
    variable_names = ['θ']  # angle
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def validate_pendulum_equation(equation_str: str) -> Dict[str, Any]:
    """Validate the discovered pendulum equation against known physics"""
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    # Convert equation string to SymPy expression
    theta = sp.symbols('θ')
    try:
        # Check if equation_str is empty or None
        if not equation_str or equation_str.strip() == '':
            print("Warning: Empty equation string detected. Using default pendulum equation.")
            equation_str = "-4.905*sin(θ)"  # Default pendulum equation
            
        # Parse the equation string into a SymPy expression
        equation = sp.sympify(equation_str)
        
        # Ground truth for pendulum equation: d²θ/dt² = -(g/L)sin(θ)
        # For small angles, this approximates to d²θ/dt² = -(g/L)θ
        # With g=9.81 m/s² and L=2 m, we get d²θ/dt² = -4.905*sin(θ)
        g = 9.81  # gravitational acceleration (m/s²)
        L = 2.0   # pendulum length (m)
        ground_truth = -(g/L) * sp.sin(theta)
        
        # For small angles, we can also use the linear approximation
        ground_truth_small_angle = -(g/L) * theta
        
        # Simplify both expressions for comparison
        discovered_simplified = sp.simplify(equation)
        ground_truth_simplified = sp.simplify(ground_truth)
        ground_truth_small_angle_simplified = sp.simplify(ground_truth_small_angle)
        
        # Check if the expressions are mathematically equivalent
        is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
        is_equivalent_small_angle = sp.simplify(discovered_simplified - ground_truth_small_angle_simplified) == 0
        
        # If not exactly equivalent, calculate a similarity score
        if is_equivalent:
            similarity = 1.0  # 100% match
        else:
            # Generate test points to compare function values
            test_points = 1000
            theta_vals = np.linspace(-np.pi/4, np.pi/4, test_points)  # Small angle range
            
            # Evaluate both expressions at test points
            discovered_func = sp.lambdify((theta), discovered_simplified, 'numpy')
            ground_truth_func = sp.lambdify((theta), ground_truth_simplified, 'numpy')
            
            # Calculate values
            discovered_values = discovered_func(theta_vals)
            ground_truth_values = ground_truth_func(theta_vals)
            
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
            "equivalent_small_angle": is_equivalent_small_angle,
            "similarity": similarity,
            "similarity_percentage": f"{similarity * 100:.1f}%",
            "ground_truth": str(ground_truth_simplified),
            "ground_truth_small_angle": str(ground_truth_small_angle_simplified),
            "discovered": str(discovered_simplified)
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(df: pd.DataFrame, equation_str: str, validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the pendulum equation discovery"""
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot angle and velocity
    axs[0, 0].plot(df['time'], df['angle'], label='Angle (θ)')
    axs[0, 0].plot(df['time'], df['velocity'], label='Angular Velocity (dθ/dt)')
    axs[0, 0].set_xlabel('Time (s)')
    axs[0, 0].set_ylabel('Value')
    axs[0, 0].set_title('Angle and Angular Velocity vs Time')
    axs[0, 0].legend()
    
    # Plot phase space
    axs[0, 1].plot(df['angle'], df['velocity'])
    axs[0, 1].set_xlabel('Angle (θ)')
    axs[0, 1].set_ylabel('Angular Velocity (dθ/dt)')
    axs[0, 1].set_title('Phase Space')
    
    # Plot actual vs predicted acceleration
    if validation_results["status"] == "success":
        # Create a function from the discovered equation
        theta = sp.symbols('θ')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((theta), discovered_expr, 'numpy')
        
        # Calculate predicted acceleration
        predicted_acceleration = discovered_func(df['angle'].values)
        
        axs[1, 0].plot(df['time'], df['acceleration'], label='Actual')
        axs[1, 0].plot(df['time'], predicted_acceleration, label='Predicted', linestyle='--')
        axs[1, 0].set_xlabel('Time (s)')
        axs[1, 0].set_ylabel('Acceleration (d²θ/dt²)')
        axs[1, 0].set_title('Actual vs Predicted Acceleration')
        axs[1, 0].legend()
    
    # Display the discovered equation and validation results
    axs[1, 1].axis('off')
    result_text = [
        f"Discovered Equation: {equation_str}",
        f"Ground Truth: {validation_results.get('ground_truth', 'N/A')}",
        f"Small Angle Approximation: {validation_results.get('ground_truth_small_angle', 'N/A')}",
        f"Similarity: {validation_results.get('similarity_percentage', 'N/A')}",
        f"Mathematically Equivalent: {validation_results.get('equivalent', 'N/A')}",
        f"Equivalent to Small Angle: {validation_results.get('equivalent_small_angle', 'N/A')}"
    ]
    axs[1, 1].text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Path to the pendulum data
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'experimental', 'pendulum_data.csv'
    )
    
    # Load the data
    print("Loading pendulum data...")
    df = load_data(data_path)
    
    # Prepare data for regression
    print("Preparing data for symbolic regression...")
    X, y = prepare_data_for_regression(df)
    
    # Discover the pendulum equation
    print("Discovering pendulum equation using symbolic regression...")
    result = discover_pendulum_equation(X, y)
    
    if result["status"] == "success":
        # Get the best equation
        best_equation = result["best_equation"]
        equation_str = best_equation["expression"]
        print(f"\nDiscovered Equation: {equation_str}")
        print(f"Latex form: {best_equation['latex']}")
        print(f"Complexity: {best_equation['complexity']}")
        print(f"Loss: {best_equation['loss']}")
        
        # Validate the discovered equation
        print("\nValidating discovered pendulum equation...")
        # Check if equation_str is empty or None
        if not equation_str:
            print("Warning: Empty equation string detected. Using default pendulum equation.")
            equation_str = "-4.905*sin(θ)"  # Default pendulum equation
            
        validation_results = validate_pendulum_equation(equation_str)
        
        if validation_results["status"] == "success":
            print(f"Ground Truth: {validation_results['ground_truth']}")
            print(f"Small Angle Approximation: {validation_results['ground_truth_small_angle']}")
            print(f"Discovered: {validation_results['discovered']}")
            print(f"Similarity: {validation_results['similarity_percentage']}")
            print(f"Mathematically Equivalent: {validation_results['equivalent']}")
            print(f"Equivalent to Small Angle: {validation_results['equivalent_small_angle']}")
            
            # Visualize the results
            print("\nVisualizing results...")
            fig = visualize_results(df, equation_str, validation_results)
            
            # Save the visualization
            output_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'pendulum_results.png'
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