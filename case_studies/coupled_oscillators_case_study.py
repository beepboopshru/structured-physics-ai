# Case Study 10: Coupled Oscillators
# Demonstrates discovering the equations of motion for coupled oscillators from position/velocity data

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from typing import Dict, List, Any, Optional, Tuple

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from hypothesis_generation.symbolic_regression import SymbolicRegressionModel
from simulation_validation.analytic_checks import AnalyticChecksValidator


def generate_coupled_oscillator_data(num_points: int = 1000, noise_level: float = 0.01) -> pd.DataFrame:
    """Generate synthetic data for two coupled oscillators
    
    Args:
        num_points: Number of data points to generate
        noise_level: Level of noise to add to the data
        
    Returns:
        DataFrame with position and velocity data for two coupled oscillators
    """
    # Time points
    t = np.linspace(0, 20, num_points)
    dt = t[1] - t[0]
    
    # Parameters for the coupled oscillators
    m1, m2 = 1.0, 1.0  # Masses
    k1, k2 = 1.0, 1.0  # Spring constants
    k_coupling = 0.5   # Coupling spring constant
    
    # Initialize arrays for positions and velocities
    x1 = np.zeros(num_points)
    x2 = np.zeros(num_points)
    v1 = np.zeros(num_points)
    v2 = np.zeros(num_points)
    a1 = np.zeros(num_points)
    a2 = np.zeros(num_points)
    
    # Initial conditions
    x1[0] = 1.0   # First mass displaced
    x2[0] = 0.0   # Second mass at equilibrium
    v1[0] = 0.0   # First mass initially at rest
    v2[0] = 0.0   # Second mass initially at rest
    
    # Calculate initial accelerations
    a1[0] = (-k1 * x1[0] - k_coupling * (x1[0] - x2[0])) / m1
    a2[0] = (-k2 * x2[0] - k_coupling * (x2[0] - x1[0])) / m2
    
    # Simulate the coupled oscillators using Verlet integration
    for i in range(1, num_points):
        # Update positions using current velocities and accelerations
        if i == 1:
            # First step uses Euler method
            x1[i] = x1[i-1] + v1[i-1] * dt + 0.5 * a1[i-1] * dt**2
            x2[i] = x2[i-1] + v2[i-1] * dt + 0.5 * a2[i-1] * dt**2
        else:
            # Verlet integration for positions
            x1[i] = 2 * x1[i-1] - x1[i-2] + a1[i-1] * dt**2
            x2[i] = 2 * x2[i-1] - x2[i-2] + a2[i-1] * dt**2
        
        # Calculate new accelerations
        a1[i] = (-k1 * x1[i] - k_coupling * (x1[i] - x2[i])) / m1
        a2[i] = (-k2 * x2[i] - k_coupling * (x2[i] - x1[i])) / m2
        
        # Update velocities
        if i == 1:
            # First step uses Euler method
            v1[i] = v1[i-1] + a1[i-1] * dt
            v2[i] = v2[i-1] + a2[i-1] * dt
        else:
            # Velocity Verlet
            v1[i] = v1[i-1] + 0.5 * (a1[i] + a1[i-1]) * dt
            v2[i] = v2[i-1] + 0.5 * (a2[i] + a2[i-1]) * dt
    
    # Add noise to the data
    x1 += np.random.normal(0, noise_level * np.max(np.abs(x1)), num_points)
    x2 += np.random.normal(0, noise_level * np.max(np.abs(x2)), num_points)
    v1 += np.random.normal(0, noise_level * np.max(np.abs(v1)), num_points)
    v2 += np.random.normal(0, noise_level * np.max(np.abs(v2)), num_points)
    a1 += np.random.normal(0, noise_level * np.max(np.abs(a1)), num_points)
    a2 += np.random.normal(0, noise_level * np.max(np.abs(a2)), num_points)
    
    # Create DataFrame
    df = pd.DataFrame({
        'time': t,
        'x1': x1,
        'x2': x2,
        'v1': v1,
        'v2': v2,
        'a1': a1,
        'a2': a2
    })
    
    return df


def discover_oscillator_equations(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the equations of motion for the coupled oscillators
    
    For coupled oscillators, we expect:
    m1*a1 = -k1*x1 - k_coupling*(x1 - x2)
    m2*a2 = -k2*x2 - k_coupling*(x2 - x1)
    
    Args:
        df: DataFrame with position, velocity, and acceleration data
        
    Returns:
        Dictionary with discovery results
    """
    # Extract relevant variables
    x1 = df['x1'].values
    x2 = df['x2'].values
    a1 = df['a1'].values
    a2 = df['a2'].values
    
    # Discover equation for the first oscillator
    print("Discovering equation for the first oscillator...")
    X1 = np.column_stack((x1, x2))
    y1 = a1
    
    # Initialize the symbolic regression model
    model1 = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[]
    )
    
    # Fit the model to discover the equation
    variable_names1 = ['x1', 'x2']  # Position variables
    result1 = model1.fit(X1, y1, variable_names=variable_names1)
    
    # Discover equation for the second oscillator
    print("Discovering equation for the second oscillator...")
    X2 = np.column_stack((x1, x2))
    y2 = a2
    
    # Initialize the symbolic regression model
    model2 = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[]
    )
    
    # Fit the model to discover the equation
    variable_names2 = ['x1', 'x2']  # Position variables
    result2 = model2.fit(X2, y2, variable_names=variable_names2)
    
    # Combine results
    if result1["status"] == "success" and result2["status"] == "success":
        return {
            "status": "success",
            "oscillator1": result1,
            "oscillator2": result2
        }
    else:
        return {"status": "error", "message": "Failed to discover one or both equations"}


def validate_oscillator_equations(discovery_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the discovered oscillator equations
    
    Args:
        discovery_result: Results from equation discovery
        
    Returns:
        Dictionary with validation results
    """
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    try:
        # Extract the discovered equations
        if discovery_result["status"] == "success":
            # First oscillator equation
            osc1_result = discovery_result["oscillator1"]
            osc1_best_equation = osc1_result["best_equation"]
            osc1_eq_str = osc1_best_equation["expression"]
            
            # Second oscillator equation
            osc2_result = discovery_result["oscillator2"]
            osc2_best_equation = osc2_result["best_equation"]
            osc2_eq_str = osc2_best_equation["expression"]
            
            # Convert equation strings to SymPy expressions
            x1, x2 = sp.symbols('x1 x2')
            osc1_expr = sp.sympify(osc1_eq_str)
            osc2_expr = sp.sympify(osc2_eq_str)
            
            # Ground truth for coupled oscillators:
            # a1 = -k1*x1/m1 - k_coupling*(x1 - x2)/m1
            # a2 = -k2*x2/m2 - k_coupling*(x2 - x1)/m2
            # With m1=m2=k1=k2=1.0 and k_coupling=0.5:
            # a1 = -x1 - 0.5*(x1 - x2) = -1.5*x1 + 0.5*x2
            # a2 = -x2 - 0.5*(x2 - x1) = -1.5*x2 + 0.5*x1
            osc1_ground_truth = -1.5*x1 + 0.5*x2
            osc2_ground_truth = -1.5*x2 + 0.5*x1
            
            # Simplify expressions for comparison
            osc1_simplified = sp.simplify(osc1_expr)
            osc2_simplified = sp.simplify(osc2_expr)
            osc1_ground_truth_simplified = sp.simplify(osc1_ground_truth)
            osc2_ground_truth_simplified = sp.simplify(osc2_ground_truth)
            
            # Check if the expressions are mathematically equivalent
            osc1_equivalent = sp.simplify(osc1_simplified - osc1_ground_truth_simplified) == 0
            osc2_equivalent = sp.simplify(osc2_simplified - osc2_ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate similarity scores
            if osc1_equivalent:
                osc1_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                x1_vals = np.linspace(-2, 2, test_points)
                x2_vals = np.linspace(-2, 2, test_points)
                
                # Create a grid of test points
                X1, X2 = np.meshgrid(x1_vals, x2_vals)
                points = np.column_stack((X1.flatten(), X2.flatten()))
                
                # Evaluate both expressions at test points
                osc1_func = sp.lambdify((x1, x2), osc1_simplified, 'numpy')
                osc1_ground_truth_func = sp.lambdify((x1, x2), osc1_ground_truth_simplified, 'numpy')
                
                osc1_values = osc1_func(points[:, 0], points[:, 1])
                osc1_ground_truth_values = osc1_ground_truth_func(points[:, 0], points[:, 1])
                
                # Calculate normalized RMSE as a similarity measure
                osc1_rmse = np.sqrt(np.mean((osc1_values - osc1_ground_truth_values)**2))
                osc1_max_val = np.max(np.abs(osc1_ground_truth_values))
                osc1_normalized_rmse = osc1_rmse / osc1_max_val
                osc1_similarity = 1.0 - osc1_normalized_rmse
                
                # Clip to 0-1 range
                osc1_similarity = max(0.0, min(1.0, osc1_similarity))
            
            if osc2_equivalent:
                osc2_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                x1_vals = np.linspace(-2, 2, test_points)
                x2_vals = np.linspace(-2, 2, test_points)
                
                # Create a grid of test points
                X1, X2 = np.meshgrid(x1_vals, x2_vals)
                points = np.column_stack((X1.flatten(), X2.flatten()))
                
                # Evaluate both expressions at test points
                osc2_func = sp.lambdify((x1, x2), osc2_simplified, 'numpy')
                osc2_ground_truth_func = sp.lambdify((x1, x2), osc2_ground_truth_simplified, 'numpy')
                
                osc2_values = osc2_func(points[:, 0], points[:, 1])
                osc2_ground_truth_values = osc2_ground_truth_func(points[:, 0], points[:, 1])
                
                # Calculate normalized RMSE as a similarity measure
                osc2_rmse = np.sqrt(np.mean((osc2_values - osc2_ground_truth_values)**2))
                osc2_max_val = np.max(np.abs(osc2_ground_truth_values))
                osc2_normalized_rmse = osc2_rmse / osc2_max_val
                osc2_similarity = 1.0 - osc2_normalized_rmse
                
                # Clip to 0-1 range
                osc2_similarity = max(0.0, min(1.0, osc2_similarity))
            
            # Calculate overall similarity
            overall_similarity = (osc1_similarity + osc2_similarity) / 2
            
            # Extract coupling terms
            # In the ground truth, the coupling terms are 0.5*x2 and 0.5*x1
            try:
                # For the first oscillator, extract coefficient of x2
                osc1_x2_coeff = osc1_simplified.coeff(x2)
                has_osc1_coupling = abs(float(osc1_x2_coeff) - 0.5) < 0.2  # Within 20% of expected value
                
                # For the second oscillator, extract coefficient of x1
                osc2_x1_coeff = osc2_simplified.coeff(x1)
                has_osc2_coupling = abs(float(osc2_x1_coeff) - 0.5) < 0.2  # Within 20% of expected value
                
                has_coupling = has_osc1_coupling and has_osc2_coupling
            except:
                has_coupling = False
            
            return {
                "status": "success",
                "oscillator1": {
                    "equivalent": osc1_equivalent,
                    "similarity": osc1_similarity,
                    "similarity_percentage": f"{osc1_similarity * 100:.1f}%",
                    "discovered": str(osc1_simplified),
                    "ground_truth": str(osc1_ground_truth_simplified)
                },
                "oscillator2": {
                    "equivalent": osc2_equivalent,
                    "similarity": osc2_similarity,
                    "similarity_percentage": f"{osc2_similarity * 100:.1f}%",
                    "discovered": str(osc2_simplified),
                    "ground_truth": str(osc2_ground_truth_simplified)
                },
                "overall_similarity": overall_similarity,
                "overall_similarity_percentage": f"{overall_similarity * 100:.1f}%",
                "has_coupling": has_coupling
            }
        else:
            return {"status": "error", "message": "Failed to discover equations"}
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(df: pd.DataFrame,
                     discovery_result: Dict[str, Any],
                     validation_result: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the coupled oscillators discovery
    
    Args:
        df: DataFrame with oscillator data
        discovery_result: Results from equation discovery
        validation_result: Results from equation validation
        
    Returns:
        Matplotlib figure with visualizations
    """
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot positions of both oscillators over time
    axs[0, 0].plot(df['time'], df['x1'], label='Oscillator 1')
    axs[0, 0].plot(df['time'], df['x2'], label='Oscillator 2')
    axs[0, 0].set_xlabel('Time')
    axs[0, 0].set_ylabel('Position')
    axs[0, 0].set_title('Oscillator Positions vs Time')
    axs[0, 0].legend()
    
    # Plot phase space for each oscillator
    axs[0, 1].plot(df['x1'], df['v1'], label='Oscillator 1')
    axs[0, 1].plot(df['x2'], df['v2'], label='Oscillator 2')
    axs[0, 1].set_xlabel('Position')
    axs[0, 1].set_ylabel('Velocity')
    axs[0, 1].set_title('Phase Space')
    axs[0, 1].legend()
    
    # Plot actual vs predicted acceleration for oscillator 1
    if discovery_result["status"] == "success" and validation_result["status"] == "success":
        # Create functions from the discovered equations
        x1, x2 = sp.symbols('x1 x2')
        
        # First oscillator
        osc1_eq_str = discovery_result["oscillator1"]["best_equation"]["expression"]
        osc1_expr = sp.sympify(osc1_eq_str)
        osc1_func = sp.lambdify((x1, x2), osc1_expr, 'numpy')
        
        # Second oscillator
        osc2_eq_str = discovery_result["oscillator2"]["best_equation"]["expression"]
        osc2_expr = sp.sympify(osc2_eq_str)
        osc2_func = sp.lambdify((x1, x2), osc2_expr, 'numpy')
        
        # Calculate predicted accelerations
        a1_pred = osc1_func(df['x1'].values, df['x2'].values)
        a2_pred = osc2_func(df['x1'].values, df['x2'].values)
        
        # Plot for oscillator 1
        axs[1, 0].plot(df['time'], df['a1'], label='Actual')
        axs[1, 0].plot(df['time'], a1_pred, label='Predicted', linestyle='--')
        axs[1, 0].set_xlabel('Time')
        axs[1, 0].set_ylabel('Acceleration')
        axs[1, 0].set_title('Oscillator 1: Actual vs Predicted Acceleration')
        axs[1, 0].legend()
    
    # Display the discovered equations and validation results
    axs[1, 1].axis('off')
    
    if validation_result["status"] == "success":
        result_text = [
            f"Oscillator 1 Equation: {validation_result['oscillator1']['discovered']}",
            f"Ground Truth: {validation_result['oscillator1']['ground_truth']}",
            f"Similarity: {validation_result['oscillator1']['similarity_percentage']}",
            f"\nOscillator 2 Equation: {validation_result['oscillator2']['discovered']}",
            f"Ground Truth: {validation_result['oscillator2']['ground_truth']}",
            f"Similarity: {validation_result['oscillator2']['similarity_percentage']}",
            f"\nOverall Similarity: {validation_result['overall_similarity_percentage']}",
            f"Coupling Detected: {validation_result['has_coupling']}"
        ]
    else:
        result_text = ["Failed to validate the oscillator equations."]
    
    axs[1, 1].text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Generate synthetic coupled oscillator data
    print("Generating synthetic coupled oscillator data...")
    df = generate_coupled_oscillator_data(num_points=1000, noise_level=0.01)
    
    # Save the generated data
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated'
    )
    os.makedirs(data_dir, exist_ok=True)
    data_path = os.path.join(data_dir, 'coupled_oscillators.csv')
    df.to_csv(data_path, index=False)
    print(f"Coupled oscillator data saved to {data_path}")
    
    # Discover the oscillator equations
    print("\nDiscovering coupled oscillator equations...")
    discovery_result = discover_oscillator_equations(df)
    
    if discovery_result["status"] == "success":
        # Get the best equations
        osc1_best_equation = discovery_result["oscillator1"]["best_equation"]
        osc2_best_equation = discovery_result["oscillator2"]["best_equation"]
        
        print(f"\nDiscovered Oscillator 1 Equation: {osc1_best_equation['expression']}")
        print(f"Latex form: {osc1_best_equation['latex']}")
        print(f"Complexity: {osc1_best_equation['complexity']}")
        print(f"Loss: {osc1_best_equation['loss']}")
        
        print(f"\nDiscovered Oscillator 2 Equation: {osc2_best_equation['expression']}")
        print(f"Latex form: {osc2_best_equation['latex']}")
        print(f"Complexity: {osc2_best_equation['complexity']}")
        print(f"Loss: {osc2_best_equation['loss']}")
        
        # Validate the discovered equations
        print("\nValidating discovered oscillator equations...")
        validation_result = validate_oscillator_equations(discovery_result)
        
        if validation_result["status"] == "success":
            print(f"Oscillator 1 Similarity: {validation_result['oscillator1']['similarity_percentage']}")
            print(f"Oscillator 2 Similarity: {validation_result['oscillator2']['similarity_percentage']}")
            print(f"Overall Similarity: {validation_result['overall_similarity_percentage']}")
            print(f"Coupling Detected: {validation_result['has_coupling']}")
            
            # Visualize the results
            print("\nVisualizing results...")
            fig = visualize_results(df, discovery_result, validation_result)
            
            # Save the visualization
            output_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'coupled_oscillators_results.png'
            )
            plt.savefig(output_path)
            print(f"Results visualization saved to {output_path}")
            
            # Show the plot
            plt.show()
        else:
            print(f"Validation error: {validation_result['message']}")
    else:
        print(f"Discovery error: {discovery_result['message']}")


if __name__ == "__main__":
    main()