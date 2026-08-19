# Case Study 5: Fluid Dynamics
# Demonstrates discovering Navier-Stokes equations from flow data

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
from simulation_validation.numerical_simulation import NumericalSimulator


def generate_fluid_flow_data(grid_size: int = 32, 
                           reynolds_number: float = 100.0,
                           time_steps: int = 100) -> Dict[str, np.ndarray]:
    """Generate synthetic fluid flow data using a simple numerical solver
    
    Args:
        grid_size: Size of the spatial grid (grid_size x grid_size)
        reynolds_number: Reynolds number for the simulation
        time_steps: Number of time steps to simulate
        
    Returns:
        Dictionary containing velocity and pressure fields
    """
    # Initialize the numerical simulator
    simulator = NumericalSimulator()
    
    # Set up the 2D domain
    x = np.linspace(0, 1, grid_size)
    y = np.linspace(0, 1, grid_size)
    t = np.linspace(0, 1, time_steps)
    X, Y = np.meshgrid(x, y)
    
    # Parameters for the simulation
    nu = 1.0 / reynolds_number  # Kinematic viscosity
    
    # Initial conditions: lid-driven cavity flow
    u = np.zeros((grid_size, grid_size, time_steps))  # x-velocity
    v = np.zeros((grid_size, grid_size, time_steps))  # y-velocity
    p = np.zeros((grid_size, grid_size, time_steps))  # pressure
    
    # Set boundary conditions: top lid moving with u=1
    u[:, -1, 0] = 1.0
    
    # Simulate the flow using a simplified solver
    print("Simulating fluid flow...")
    for i in range(1, time_steps):
        # Use the numerical simulator to advance the solution
        result = simulator.solve_navier_stokes_2d(
            u[:, :, i-1], v[:, :, i-1], p[:, :, i-1],
            dx=1.0/grid_size, dy=1.0/grid_size, dt=0.01,
            nu=nu
        )
        
        u[:, :, i] = result['u']
        v[:, :, i] = result['v']
        p[:, :, i] = result['p']
        
        # Maintain boundary conditions
        u[:, -1, i] = 1.0  # Top lid
        u[:, 0, i] = 0.0   # Bottom wall
        u[0, :, i] = 0.0   # Left wall
        u[-1, :, i] = 0.0  # Right wall
        
        v[:, -1, i] = 0.0  # Top lid
        v[:, 0, i] = 0.0   # Bottom wall
        v[0, :, i] = 0.0   # Left wall
        v[-1, :, i] = 0.0  # Right wall
    
    return {
        'x': x,
        'y': y,
        't': t,
        'u': u,
        'v': v,
        'p': p
    }


def prepare_data_for_pde_discovery(flow_data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare the fluid flow data for PDE discovery
    
    Args:
        flow_data: Dictionary containing the flow data
        
    Returns:
        Tuple of (input_data, output_data) for PDE discovery
    """
    # Extract data
    x = flow_data['x']
    y = flow_data['y']
    t = flow_data['t']
    u = flow_data['u']
    v = flow_data['v']
    p = flow_data['p']
    
    # Sample points from the domain (to reduce computational load)
    grid_size = len(x)
    time_steps = len(t)
    sample_size = 5000
    
    # Randomly sample points from the interior (not boundaries)
    i_indices = np.random.randint(1, grid_size-1, sample_size)
    j_indices = np.random.randint(1, grid_size-1, sample_size)
    k_indices = np.random.randint(1, time_steps, sample_size)
    
    # Create input data: (x, y, t)
    input_data = np.zeros((sample_size, 3))
    input_data[:, 0] = x[i_indices]
    input_data[:, 1] = y[j_indices]
    input_data[:, 2] = t[k_indices]
    
    # Create output data: (u, v, p)
    output_data = np.zeros((sample_size, 3))
    for idx in range(sample_size):
        i, j, k = i_indices[idx], j_indices[idx], k_indices[idx]
        output_data[idx, 0] = u[i, j, k]
        output_data[idx, 1] = v[i, j, k]
        output_data[idx, 2] = p[i, j, k]
    
    return input_data, output_data


def discover_navier_stokes(input_data: np.ndarray, output_data: np.ndarray) -> Dict[str, Any]:
    """Discover the Navier-Stokes equations using neural PDE discovery
    
    Args:
        input_data: Input data (x, y, t)
        output_data: Output data (u, v, p)
        
    Returns:
        Dictionary containing the discovered equations and model
    """
    # Initialize the neural PDE model
    model = NeuralPDEModel(
        hidden_layers=[50, 50, 50],  # Deeper network for complex fluid dynamics
        activation="tanh",
        learning_rate=0.001
    )
    
    # Set up the PDE problem
    # For Navier-Stokes, we're looking for the momentum and continuity equations
    geometry = [(0, 1), (0, 1), (0, 1)]  # x, y, t domains
    
    # Set up the model to discover the governing equations
    result = model.discover_pde(
        input_data, output_data,
        geometry=geometry,
        variable_names=['x', 'y', 't'],
        output_names=['u', 'v', 'p'],
        max_epochs=1000,
        patience=50
    )
    
    return result


def validate_navier_stokes(discovered_model: Dict[str, Any], 
                         flow_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Validate the discovered Navier-Stokes equations
    
    Args:
        discovered_model: The discovered model
        flow_data: The original flow data
        
    Returns:
        Dictionary containing validation results
    """
    # Initialize the numerical simulator
    simulator = NumericalSimulator()
    
    try:
        # Extract the discovered model
        model_type = discovered_model.get('model_type', 'neural')
        model_params = discovered_model.get('model_params', {})
        equations = discovered_model.get('equations', [])
        
        # Extract data
        x = flow_data['x']
        y = flow_data['y']
        t = flow_data['t']
        u_true = flow_data['u']
        v_true = flow_data['v']
        p_true = flow_data['p']
        
        # Generate predictions using the discovered model
        grid_size = len(x)
        time_steps = len(t)
        
        # Use the model to predict at a few time steps to save computation
        validation_steps = min(10, time_steps)
        step_indices = np.linspace(0, time_steps-1, validation_steps, dtype=int)
        
        # Initialize arrays for predictions
        u_pred = np.zeros((grid_size, grid_size, validation_steps))
        v_pred = np.zeros((grid_size, grid_size, validation_steps))
        p_pred = np.zeros((grid_size, grid_size, validation_steps))
        
        # Generate predictions
        for k, time_idx in enumerate(step_indices):
            time_val = t[time_idx]
            for i in range(grid_size):
                for j in range(grid_size):
                    # Create input point
                    input_point = np.array([[x[i], y[j], time_val]])
                    
                    # Get prediction from the model
                    prediction = model.predict(input_point, model_params)
                    
                    # Store prediction
                    u_pred[i, j, k] = prediction[0, 0]
                    v_pred[i, j, k] = prediction[0, 1]
                    p_pred[i, j, k] = prediction[0, 2]
        
        # Calculate metrics
        u_true_sampled = u_true[:, :, step_indices]
        v_true_sampled = v_true[:, :, step_indices]
        p_true_sampled = p_true[:, :, step_indices]
        
        u_mse = np.mean((u_pred - u_true_sampled)**2)
        v_mse = np.mean((v_pred - v_true_sampled)**2)
        p_mse = np.mean((p_pred - p_true_sampled)**2)
        
        total_mse = (u_mse + v_mse + p_mse) / 3
        rmse = np.sqrt(total_mse)
        
        # Calculate normalized RMSE
        max_val = max(np.max(np.abs(u_true_sampled)), 
                     np.max(np.abs(v_true_sampled)), 
                     np.max(np.abs(p_true_sampled)))
        normalized_rmse = rmse / max_val
        
        # Calculate accuracy as 1 - normalized_rmse (clipped to 0-1 range)
        accuracy = max(0.0, min(1.0, 1.0 - normalized_rmse))
        
        # Check if the discovered equations match the Navier-Stokes form
        # This is a simplified check - in reality, this would be more sophisticated
        has_continuity = any("div" in eq.lower() or "∇·" in eq for eq in equations)
        has_momentum = any("grad p" in eq.lower() or "∇p" in eq for eq in equations)
        has_viscosity = any("laplacian" in eq.lower() or "∇²" in eq for eq in equations)
        
        navier_stokes_form = has_continuity and has_momentum and has_viscosity
        
        return {
            "status": "success",
            "accuracy": accuracy,
            "accuracy_percentage": f"{accuracy * 100:.1f}%",
            "rmse": rmse,
            "u_mse": u_mse,
            "v_mse": v_mse,
            "p_mse": p_mse,
            "navier_stokes_form": navier_stokes_form,
            "has_continuity": has_continuity,
            "has_momentum": has_momentum,
            "has_viscosity": has_viscosity,
            "discovered_equations": equations
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(flow_data: Dict[str, np.ndarray], 
                     discovered_model: Dict[str, Any],
                     validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the Navier-Stokes discovery
    
    Args:
        flow_data: The original flow data
        discovered_model: The discovered model
        validation_results: Validation results
        
    Returns:
        Matplotlib figure with visualizations
    """
    # Create a figure with subplots
    fig = plt.figure(figsize=(15, 12))
    
    # Extract data
    x = flow_data['x']
    y = flow_data['y']
    u = flow_data['u']
    v = flow_data['v']
    p = flow_data['p']
    
    # Select a time step to visualize
    time_step = -1  # Last time step
    
    # Plot velocity magnitude
    ax1 = fig.add_subplot(2, 2, 1)
    velocity_magnitude = np.sqrt(u[:, :, time_step]**2 + v[:, :, time_step]**2)
    im1 = ax1.imshow(velocity_magnitude, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    ax1.set_title('Velocity Magnitude')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    plt.colorbar(im1, ax=ax1)
    
    # Plot pressure field
    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(p[:, :, time_step], origin='lower', extent=[0, 1, 0, 1], cmap='coolwarm')
    ax2.set_title('Pressure Field')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    plt.colorbar(im2, ax=ax2)
    
    # Plot velocity vectors
    ax3 = fig.add_subplot(2, 2, 3)
    # Subsample for clearer visualization
    skip = 2
    ax3.quiver(x[::skip], y[::skip], 
              u[::skip, ::skip, time_step], 
              v[::skip, ::skip, time_step],
              scale=20)
    ax3.set_title('Velocity Vectors')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    
    # Display the discovered equations and validation results
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    result_text = [
        f"Accuracy: {validation_results.get('accuracy_percentage', 'N/A')}",
        f"RMSE: {validation_results.get('rmse', 'N/A'):.6f}",
        f"Navier-Stokes Form: {validation_results.get('navier_stokes_form', 'N/A')}",
        f"Has Continuity Equation: {validation_results.get('has_continuity', 'N/A')}",
        f"Has Momentum Equation: {validation_results.get('has_momentum', 'N/A')}",
        f"Has Viscosity Term: {validation_results.get('has_viscosity', 'N/A')}",
        "\nDiscovered Equations:"
    ]
    
    # Add the discovered equations
    equations = validation_results.get('discovered_equations', [])
    for i, eq in enumerate(equations):
        result_text.append(f"Equation {i+1}: {eq}")
    
    ax4.text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Generate synthetic fluid flow data
    print("Generating synthetic fluid flow data...")
    flow_data = generate_fluid_flow_data(grid_size=32, reynolds_number=100.0, time_steps=100)
    
    # Save a snapshot of the data
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated'
    )
    os.makedirs(data_dir, exist_ok=True)
    
    # Save velocity magnitude at the final time step
    plt.figure(figsize=(8, 8))
    velocity_magnitude = np.sqrt(flow_data['u'][:, :, -1]**2 + flow_data['v'][:, :, -1]**2)
    plt.imshow(velocity_magnitude, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    plt.colorbar(label='Velocity Magnitude')
    plt.title('Lid-Driven Cavity Flow')
    plt.xlabel('x')
    plt.ylabel('y')
    
    data_image_path = os.path.join(data_dir, 'fluid_flow_snapshot.png')
    plt.savefig(data_image_path)
    plt.close()
    print(f"Flow snapshot saved to {data_image_path}")
    
    # Prepare data for PDE discovery
    print("Preparing data for PDE discovery...")
    input_data, output_data = prepare_data_for_pde_discovery(flow_data)
    
    # Discover the Navier-Stokes equations