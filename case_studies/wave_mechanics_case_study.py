# Case Study 9: Wave Mechanics
# Demonstrates discovering wave equations from oscillation data

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from typing import Dict, List, Any, Optional, Tuple
from mpl_toolkits.mplot3d import Axes3D

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from hypothesis_generation.neural_pde import NeuralPDEModel
from hypothesis_generation.symbolic_regression import SymbolicRegressionModel
from simulation_validation.analytic_checks import AnalyticChecksValidator


def generate_wave_data(grid_size: int = 50, 
                     time_steps: int = 100,
                     noise_level: float = 0.02) -> Dict[str, np.ndarray]:
    """Generate synthetic wave propagation data
    
    Args:
        grid_size: Size of the spatial grid
        time_steps: Number of time steps to simulate
        noise_level: Level of noise to add to the data
        
    Returns:
        Dictionary containing wave data
    """
    # Set up the 1D domain
    x = np.linspace(0, 1, grid_size)  # Spatial domain [0, 1]
    t = np.linspace(0, 1, time_steps)  # Time domain [0, 1]
    
    # Initialize wave displacement array
    u = np.zeros((grid_size, time_steps))
    
    # Wave parameters
    c = 1.0  # Wave speed
    k = 2 * np.pi * 5  # Wave number (5 cycles in the domain)
    omega = c * k  # Angular frequency
    
    # Generate traveling wave: u(x,t) = A * sin(kx - ωt)
    A = 1.0  # Amplitude
    for i, x_val in enumerate(x):
        for j, t_val in enumerate(t):
            u[i, j] = A * np.sin(k * x_val - omega * t_val)
    
    # Add noise to the data
    u += np.random.normal(0, noise_level * A, u.shape)
    
    # Calculate spatial and temporal derivatives for validation
    # Spatial derivative (∂u/∂x)
    du_dx = np.zeros_like(u)
    for j in range(time_steps):
        for i in range(1, grid_size-1):
            du_dx[i, j] = (u[i+1, j] - u[i-1, j]) / (x[i+1] - x[i-1])
    
    # Second spatial derivative (∂²u/∂x²)
    d2u_dx2 = np.zeros_like(u)
    for j in range(time_steps):
        for i in range(1, grid_size-1):
            d2u_dx2[i, j] = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / ((x[i+1] - x[i])**2)
    
    # Temporal derivative (∂u/∂t)
    du_dt = np.zeros_like(u)
    for i in range(grid_size):
        for j in range(1, time_steps-1):
            du_dt[i, j] = (u[i, j+1] - u[i, j-1]) / (t[j+1] - t[j-1])
    
    # Second temporal derivative (∂²u/∂t²)
    d2u_dt2 = np.zeros_like(u)
    for i in range(grid_size):
        for j in range(1, time_steps-1):
            d2u_dt2[i, j] = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / ((t[j+1] - t[j])**2)
    
    return {
        'x': x,
        't': t,
        'u': u,
        'du_dx': du_dx,
        'd2u_dx2': d2u_dx2,
        'du_dt': du_dt,
        'd2u_dt2': d2u_dt2
    }


def prepare_data_for_wave_equation_discovery(wave_data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare data for discovering the wave equation
    
    Args:
        wave_data: Dictionary containing wave data
        
    Returns:
        Tuple of (input_data, output_data) for PDE discovery
    """
    # Extract data
    x = wave_data['x']
    t = wave_data['t']
    u = wave_data['u']
    d2u_dx2 = wave_data['d2u_dx2']
    d2u_dt2 = wave_data['d2u_dt2']
    
    # Sample points from the domain (to reduce computational load)
    grid_size = len(x)
    time_steps = len(t)
    sample_size = 5000
    
    # Randomly sample points from the interior (not boundaries)
    i_indices = np.random.randint(1, grid_size-1, sample_size)
    j_indices = np.random.randint(1, time_steps-1, sample_size)
    
    # Create input data: (x, t, d2u_dx2)
    input_data = np.zeros((sample_size, 3))
    for idx in range(sample_size):
        i, j = i_indices[idx], j_indices[idx]
        input_data[idx, 0] = x[i]
        input_data[idx, 1] = t[j]
        input_data[idx, 2] = d2u_dx2[i, j]
    
    # Create output data: (d2u_dt2)
    output_data = np.zeros(sample_size)
    for idx in range(sample_size):
        i, j = i_indices[idx], j_indices[idx]
        output_data[idx] = d2u_dt2[i, j]
    
    return input_data, output_data


def discover_wave_equation(input_data: np.ndarray, output_data: np.ndarray) -> Dict[str, Any]:
    """Discover the wave equation using symbolic regression
    
    For the wave equation, we expect: ∂²u/∂t² = c² * ∂²u/∂x²
    
    Args:
        input_data: Input data (x, t, d2u_dx2)
        output_data: Output data (d2u_dt2)
        
    Returns:
        Dictionary containing the discovered equation and model
    """
    # Extract the second spatial derivative as the feature
    X = input_data[:, 2].reshape(-1, 1)  # d2u_dx2
    y = output_data  # d2u_dt2
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[]
    )
    
    # Fit the model to discover the equation
    variable_names = ['d2u_dx2']  # Second spatial derivative
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def validate_wave_equation(discovered_model: Dict[str, Any], 
                         wave_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Validate the discovered wave equation
    
    Args:
        discovered_model: The discovered model
        wave_data: The original wave data
        
    Returns:
        Dictionary containing validation results
    """
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    try:
        # Extract the discovered equation
        if discovered_model["status"] == "success":
            best_equation = discovered_model["best_equation"]
            equation_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            d2u_dx2 = sp.symbols('d2u_dx2')
            discovered_expr = sp.sympify(equation_str)
            
            # Ground truth for wave equation: ∂²u/∂t² = c² * ∂²u/∂x²
            # With c=1, we get ∂²u/∂t² = ∂²u/∂x²
            ground_truth = d2u_dx2
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                similarity = 1.0  # 100% match
            else:
                # Extract data for comparison
                d2u_dx2_vals = wave_data['d2u_dx2'].flatten()
                d2u_dt2_vals = wave_data['d2u_dt2'].flatten()
                
                # Remove boundary points
                valid_indices = np.where(~np.isclose(d2u_dx2_vals, 0) & ~np.isclose(d2u_dt2_vals, 0))[0]
                d2u_dx2_vals = d2u_dx2_vals[valid_indices]
                d2u_dt2_vals = d2u_dt2_vals[valid_indices]
                
                # Sample a subset for efficiency
                sample_size = min(5000, len(valid_indices))
                sample_indices = np.random.choice(len(valid_indices), sample_size, replace=False)
                d2u_dx2_sample = d2u_dx2_vals[sample_indices]
                d2u_dt2_sample = d2u_dt2_vals[sample_indices]
                
                # Evaluate both expressions
                discovered_func = sp.lambdify((d2u_dx2), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((d2u_dx2), ground_truth_simplified, 'numpy')
                
                discovered_values = discovered_func(d2u_dx2_sample)
                ground_truth_values = ground_truth_func(d2u_dx2_sample)
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values))
                normalized_rmse = rmse / max_val
                similarity = 1.0 - normalized_rmse
                
                # Clip to 0-1 range
                similarity = max(0.0, min(1.0, similarity))
            
            # Extract the wave speed coefficient
            # For the wave equation ∂²u/∂t² = c² * ∂²u/∂x², we want to extract c²
            try:
                if is_equivalent:
                    # If exactly equivalent, check the coefficient
                    coeff = sp.simplify(discovered_simplified / ground_truth_simplified)
                    wave_speed_squared = float(coeff)
                    wave_speed = np.sqrt(abs(wave_speed_squared)) * np.sign(wave_speed_squared)
                else:
                    # Estimate the coefficient from the data
                    # For ∂²u/∂t² = c² * ∂²u/∂x², the coefficient c² is the ratio
                    ratio = d2u_dt2_sample / d2u_dx2_sample
                    wave_speed_squared = np.mean(ratio)
                    wave_speed = np.sqrt(abs(wave_speed_squared)) * np.sign(wave_speed_squared)
            except:
                wave_speed = 1.0  # Default if extraction fails
            
            return {
                "status": "success",
                "is_wave_equation": is_equivalent or similarity > 0.9,
                "similarity": similarity,
                "similarity_percentage": f"{similarity * 100:.1f}%",
                "wave_speed": wave_speed,
                "discovered_equation": equation_str,
                "ground_truth": "d2u_dt2 = d2u_dx2"  # With c=1
            }
        else:
            return {"status": "error", "message": "Failed to discover equation"}
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(wave_data: Dict[str, np.ndarray],
                     discovered_model: Dict[str, Any],
                     validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the wave equation discovery
    
    Args:
        wave_data: The original wave data
        discovered_model: The discovered model
        validation_results: Validation results
        
    Returns:
        Matplotlib figure with visualizations
    """
    # Create a figure with subplots
    fig = plt.figure(figsize=(15, 12))
    
    # Extract data
    x = wave_data['x']
    t = wave_data['t']
    u = wave_data['u']
    d2u_dx2 = wave_data['d2u_dx2']
    d2u_dt2 = wave_data['d2u_dt2']
    
    # Plot wave displacement at different time steps
    ax1 = fig.add_subplot(2, 2, 1)
    time_indices = [0, len(t)//4, len(t)//2, 3*len(t)//4, -1]
    for idx in time_indices:
        ax1.plot(x, u[:, idx], label=f't = {t[idx]:.2f}')
    ax1.set_xlabel('Position (x)')
    ax1.set_ylabel('Displacement (u)')
    ax1.set_title('Wave Displacement at Different Times')
    ax1.legend()
    
    # Plot wave displacement as a 2D heatmap
    ax2 = fig.add_subplot(2, 2, 2)
    X, T = np.meshgrid(x, t, indexing='ij')
    c = ax2.pcolormesh(X, T, u, cmap='viridis', shading='auto')
    ax2.set_xlabel('Position (x)')
    ax2.set_ylabel('Time (t)')
    ax2.set_title('Wave Displacement Heatmap')
    fig.colorbar(c, ax=ax2, label='Displacement (u)')
    
    # Plot the relationship between d2u_dt2 and d2u_dx2
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Flatten the arrays and remove boundary points
    d2u_dx2_flat = d2u_dx2[1:-1, 1:-1].flatten()
    d2u_dt2_flat = d2u_dt2[1:-1, 1:-1].flatten()
    
    # Sample points for clarity
    sample_size = min(5000, len(d2u_dx2_flat))
    sample_indices = np.random.choice(len(d2u_dx2_flat), sample_size, replace=False)
    
    ax3.scatter(d2u_dx2_flat[sample_indices], d2u_dt2_flat[sample_indices], 
               alpha=0.5, s=5, label='Data Points')
    
    # Plot the discovered relationship
    if discovered_model["status"] == "success" and validation_results["status"] == "success":
        # Create a line for the discovered equation
        x_range = np.linspace(min(d2u_dx2_flat), max(d2u_dx2_flat), 100)
        
        # Get the discovered equation
        equation_str = discovered_model["best_equation"]["expression"]
        d2u_dx2_sym = sp.symbols('d2u_dx2')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((d2u_dx2_sym), discovered_expr, 'numpy')
        
        # Plot the discovered equation
        y_discovered = discovered_func(x_range)
        ax3.plot(x_range, y_discovered, 'r-', linewidth=2, label='Discovered Equation')
        
        # Plot the ground truth (with c=1)
        ax3.plot(x_range, x_range, 'g--', linewidth=2, label='Ground Truth (c=1)')
    
    ax3.set_xlabel('∂²u/∂x²')
    ax3.set_ylabel('∂²u/∂t²')
    ax3.set_title('Relationship Between Spatial and Temporal Derivatives')
    ax3.legend()
    
    # Display the discovered equation and validation results
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    
    if validation_results["status"] == "success":
        result_text = [
            f"Discovered Wave Equation: ∂²u/∂t² = {validation_results['discovered_equation']}",
            f"Ground Truth: ∂²u/∂t² = c² * ∂²u/∂x² (with c=1)",
            f"Similarity: {validation_results['similarity_percentage']}",
            f"Is Wave Equation: {validation_results['is_wave_equation']}",
            f"Estimated Wave Speed: {validation_results['wave_speed']:.4f}"
        ]
    else:
        result_text = ["Failed to validate the wave equation."]
    
    ax4.text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Generate synthetic wave data
    print("Generating synthetic wave data...")
    wave_data = generate_wave_data(grid_size=50, time_steps=100, noise_level=0.02)
    
    # Save a snapshot of the data
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated'
    )
    os.makedirs(data_dir, exist_ok=True)
    
    # Save wave displacement at the final time step
    plt.figure(figsize=(10, 6))
    plt.plot(wave_data['x'], wave_data['u'][:, -1])
    plt.title('Wave Displacement at Final Time Step')
    plt.xlabel('Position (x)')
    plt.ylabel('Displacement (u)')
    
    data_image_path = os.path.join(data_dir, 'wave_snapshot.png')
    plt.savefig(data_image_path)
    plt.close()
    print(f"Wave snapshot saved to {data_image_path}")
    
    # Prepare data for wave equation discovery
    print("Preparing data for wave equation discovery...")
    input_data, output_data = prepare_data_for_wave_equation_discovery(wave_data)
    
    # Discover the wave equation
    print("Discovering wave equation using symbolic regression...")
    discovered_model = discover_wave_equation(input_data, output_data)
    
    if discovered_model["status"] == "success":
        # Get the best equation
        best_equation = discovered_model["best_equation"]
        equation_str = best_equation["expression"]
        print(f"\nDiscovered Wave Equation: ∂²u/∂t² = {equation_str}")
        print(f"Latex form: {best_equation['latex']}")
        print(f"Complexity: {best_equation['complexity']}")
        print(f"Loss: {best_equation['loss']}")
        
        # Validate the discovered equation
        print("\nValidating discovered wave equation...")
        validation_results = validate_wave_equation(discovered_model, wave_data)
        
        if validation_results["status"] == "success":
            print(f"Is Wave Equation: {validation_results['is_wave_equation']}")
            print(f"Similarity: {validation_results['similarity_percentage']}")
            print(f"Estimated Wave Speed: {validation_results['wave_speed']:.4f}")
            
            # Visualize the results
            print("\nVisualizing results...")
            fig = visualize_results(wave_data, discovered_model, validation_results)
            
            # Save the visualization
            output_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'wave_mechanics_results.png'
            )
            plt.savefig(output_path)
            print(f"Results visualization saved to {output_path}")
            
            # Show the plot
            plt.show()
        else:
            print(f"Validation error: {validation_results['message']}")
    else:
        print(f"Discovery error: {discovered_model['message']}")


if __name__ == "__main__":
    main()