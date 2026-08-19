# Case Study 6: Electromagnetic Fields
# Demonstrates discovering Maxwell's equations from electromagnetic field data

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


def generate_electromagnetic_data(grid_size: int = 20, 
                                time_steps: int = 50,
                                noise_level: float = 0.02) -> Dict[str, np.ndarray]:
    """Generate synthetic electromagnetic field data
    
    Args:
        grid_size: Size of the spatial grid (grid_size x grid_size x grid_size)
        time_steps: Number of time steps to simulate
        noise_level: Level of noise to add to the data
        
    Returns:
        Dictionary containing electromagnetic field data
    """
    # Set up the 3D domain
    x = np.linspace(-1, 1, grid_size)
    y = np.linspace(-1, 1, grid_size)
    z = np.linspace(-1, 1, grid_size)
    t = np.linspace(0, 2, time_steps)
    
    # Create meshgrid for easier indexing
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    # Initialize field arrays
    E_x = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Electric field x-component
    E_y = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Electric field y-component
    E_z = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Electric field z-component
    B_x = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Magnetic field x-component
    B_y = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Magnetic field y-component
    B_z = np.zeros((grid_size, grid_size, grid_size, time_steps))  # Magnetic field z-component
    
    # Generate electromagnetic wave data
    # We'll simulate a plane wave propagating in the z-direction
    # E = E_0 * sin(kz - ωt) * x̂
    # B = B_0 * sin(kz - ωt) * ŷ
    
    # Wave parameters
    omega = 2.0 * np.pi  # Angular frequency
    k = omega  # Wave number (speed of light = 1)
    E_0 = 1.0  # Electric field amplitude
    B_0 = E_0  # Magnetic field amplitude (in natural units)
    
    # Generate the fields at each time step
    for i, t_val in enumerate(t):
        # Electric field (polarized in x-direction)
        E_x[:, :, :, i] = E_0 * np.sin(k * Z - omega * t_val)
        
        # Magnetic field (polarized in y-direction)
        B_y[:, :, :, i] = B_0 * np.sin(k * Z - omega * t_val)
    
    # Add noise to the data
    E_x += np.random.normal(0, noise_level * E_0, E_x.shape)
    E_y += np.random.normal(0, noise_level * E_0, E_y.shape)
    E_z += np.random.normal(0, noise_level * E_0, E_z.shape)
    B_x += np.random.normal(0, noise_level * B_0, B_x.shape)
    B_y += np.random.normal(0, noise_level * B_0, B_y.shape)
    B_z += np.random.normal(0, noise_level * B_0, B_z.shape)
    
    return {
        'x': x,
        'y': y,
        'z': z,
        't': t,
        'E_x': E_x,
        'E_y': E_y,
        'E_z': E_z,
        'B_x': B_x,
        'B_y': B_y,
        'B_z': B_z
    }


def calculate_field_derivatives(field_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Calculate spatial and temporal derivatives of the electromagnetic fields
    
    Args:
        field_data: Dictionary containing electromagnetic field data
        
    Returns:
        Dictionary containing field derivatives
    """
    # Extract data
    x = field_data['x']
    y = field_data['y']
    z = field_data['z']
    t = field_data['t']
    E_x = field_data['E_x']
    E_y = field_data['E_y']
    E_z = field_data['E_z']
    B_x = field_data['B_x']
    B_y = field_data['B_y']
    B_z = field_data['B_z']
    
    # Calculate spatial step sizes
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dz = z[1] - z[0]
    dt = t[1] - t[0]
    
    # Initialize derivative arrays
    # Spatial derivatives of E
    dEx_dx = np.zeros_like(E_x)
    dEy_dy = np.zeros_like(E_y)
    dEz_dz = np.zeros_like(E_z)
    
    # Spatial derivatives of B
    dBx_dx = np.zeros_like(B_x)
    dBy_dy = np.zeros_like(B_y)
    dBz_dz = np.zeros_like(B_z)
    
    # Cross derivatives for curl
    dEz_dy = np.zeros_like(E_z)
    dEy_dz = np.zeros_like(E_y)
    dEx_dz = np.zeros_like(E_x)
    dEz_dx = np.zeros_like(E_z)
    dEy_dx = np.zeros_like(E_y)
    dEx_dy = np.zeros_like(E_x)
    
    dBz_dy = np.zeros_like(B_z)
    dBy_dz = np.zeros_like(B_y)
    dBx_dz = np.zeros_like(B_x)
    dBz_dx = np.zeros_like(B_z)
    dBy_dx = np.zeros_like(B_y)
    dBx_dy = np.zeros_like(B_x)
    
    # Temporal derivatives
    dEx_dt = np.zeros_like(E_x)
    dEy_dt = np.zeros_like(E_y)
    dEz_dt = np.zeros_like(E_z)
    dBx_dt = np.zeros_like(B_x)
    dBy_dt = np.zeros_like(B_y)
    dBz_dt = np.zeros_like(B_z)
    
    # Calculate derivatives using central differences
    # For interior points
    grid_size = len(x)
    time_steps = len(t)
    
    # Spatial derivatives (central difference)
    for i in range(1, grid_size-1):
        for j in range(1, grid_size-1):
            for k in range(1, grid_size-1):
                for l in range(time_steps):
                    # Divergence components
                    dEx_dx[i, j, k, l] = (E_x[i+1, j, k, l] - E_x[i-1, j, k, l]) / (2*dx)
                    dEy_dy[i, j, k, l] = (E_y[i, j+1, k, l] - E_y[i, j-1, k, l]) / (2*dy)
                    dEz_dz[i, j, k, l] = (E_z[i, j, k+1, l] - E_z[i, j, k-1, l]) / (2*dz)
                    
                    dBx_dx[i, j, k, l] = (B_x[i+1, j, k, l] - B_x[i-1, j, k, l]) / (2*dx)
                    dBy_dy[i, j, k, l] = (B_y[i, j+1, k, l] - B_y[i, j-1, k, l]) / (2*dy)
                    dBz_dz[i, j, k, l] = (B_z[i, j, k+1, l] - B_z[i, j, k-1, l]) / (2*dz)
                    
                    # Curl components
                    dEz_dy[i, j, k, l] = (E_z[i, j+1, k, l] - E_z[i, j-1, k, l]) / (2*dy)
                    dEy_dz[i, j, k, l] = (E_y[i, j, k+1, l] - E_y[i, j, k-1, l]) / (2*dz)
                    dEx_dz[i, j, k, l] = (E_x[i, j, k+1, l] - E_x[i, j, k-1, l]) / (2*dz)
                    dEz_dx[i, j, k, l] = (E_z[i+1, j, k, l] - E_z[i-1, j, k, l]) / (2*dx)
                    dEy_dx[i, j, k, l] = (E_y[i+1, j, k, l] - E_y[i-1, j, k, l]) / (2*dx)
                    dEx_dy[i, j, k, l] = (E_x[i, j+1, k, l] - E_x[i, j-1, k, l]) / (2*dy)
                    
                    dBz_dy[i, j, k, l] = (B_z[i, j+1, k, l] - B_z[i, j-1, k, l]) / (2*dy)
                    dBy_dz[i, j, k, l] = (B_y[i, j, k+1, l] - B_y[i, j, k-1, l]) / (2*dz)
                    dBx_dz[i, j, k, l] = (B_x[i, j, k+1, l] - B_x[i, j, k-1, l]) / (2*dz)
                    dBz_dx[i, j, k, l] = (B_z[i+1, j, k, l] - B_z[i-1, j, k, l]) / (2*dx)
                    dBy_dx[i, j, k, l] = (B_y[i+1, j, k, l] - B_y[i-1, j, k, l]) / (2*dx)
                    dBx_dy[i, j, k, l] = (B_x[i, j+1, k, l] - B_x[i, j-1, k, l]) / (2*dy)
    
    # Temporal derivatives (central difference)
    for l in range(1, time_steps-1):
        dEx_dt[:, :, :, l] = (E_x[:, :, :, l+1] - E_x[:, :, :, l-1]) / (2*dt)
        dEy_dt[:, :, :, l] = (E_y[:, :, :, l+1] - E_y[:, :, :, l-1]) / (2*dt)
        dEz_dt[:, :, :, l] = (E_z[:, :, :, l+1] - E_z[:, :, :, l-1]) / (2*dt)
        dBx_dt[:, :, :, l] = (B_x[:, :, :, l+1] - B_x[:, :, :, l-1]) / (2*dt)
        dBy_dt[:, :, :, l] = (B_y[:, :, :, l+1] - B_y[:, :, :, l-1]) / (2*dt)
        dBz_dt[:, :, :, l] = (B_z[:, :, :, l+1] - B_z[:, :, :, l-1]) / (2*dt)
    
    # Calculate divergence and curl
    div_E = dEx_dx + dEy_dy + dEz_dz
    div_B = dBx_dx + dBy_dy + dBz_dz
    
    curl_E_x = dEz_dy - dEy_dz
    curl_E_y = dEx_dz - dEz_dx
    curl_E_z = dEy_dx - dEx_dy
    
    curl_B_x = dBz_dy - dBy_dz
    curl_B_y = dBx_dz - dBz_dx
    curl_B_z = dBy_dx - dBx_dy
    
    return {
        'div_E': div_E,
        'div_B': div_B,
        'curl_E_x': curl_E_x,
        'curl_E_y': curl_E_y,
        'curl_E_z': curl_E_z,
        'curl_B_x': curl_B_x,
        'curl_B_y': curl_B_y,
        'curl_B_z': curl_B_z,
        'dEx_dt': dEx_dt,
        'dEy_dt': dEy_dt,
        'dEz_dt': dEz_dt,
        'dBx_dt': dBx_dt,
        'dBy_dt': dBy_dt,
        'dBz_dt': dBz_dt
    }


def prepare_data_for_maxwell_discovery(field_data: Dict[str, np.ndarray], 
                                     derivatives: Dict[str, np.ndarray]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Prepare data for discovering Maxwell's equations
    
    Args:
        field_data: Dictionary containing electromagnetic field data
        derivatives: Dictionary containing field derivatives
        
    Returns:
        Dictionary containing prepared data for each Maxwell equation
    """
    # Sample points from the domain (to reduce computational load)
    grid_size = len(field_data['x'])
    time_steps = len(field_data['t'])
    sample_size = 5000
    
    # Randomly sample points from the interior (not boundaries or initial/final times)
    i_indices = np.random.randint(1, grid_size-1, sample_size)
    j_indices = np.random.randint(1, grid_size-1, sample_size)
    k_indices = np.random.randint(1, grid_size-1, sample_size)
    l_indices = np.random.randint(1, time_steps-1, sample_size)
    
    # Extract field data and derivatives at sampled points
    E_x = field_data['E_x']
    E_y = field_data['E_y']
    E_z = field_data['E_z']
    B_x = field_data['B_x']
    B_y = field_data['B_y']
    B_z = field_data['B_z']
    
    div_E = derivatives['div_E']
    div_B = derivatives['div_B']
    curl_E_x = derivatives['curl_E_x']
    curl_E_y = derivatives['curl_E_y']
    curl_E_z = derivatives['curl_E_z']
    curl_B_x = derivatives['curl_B_x']
    curl_B_y = derivatives['curl_B_y']
    curl_B_z = derivatives['curl_B_z']
    dBx_dt = derivatives['dBx_dt']
    dBy_dt = derivatives['dBy_dt']
    dBz_dt = derivatives['dBz_dt']
    dEx_dt = derivatives['dEx_dt']
    dEy_dt = derivatives['dEy_dt']
    dEz_dt = derivatives['dEz_dt']
    
    # Prepare data for Gauss's law for electric field (∇·E = ρ/ε₀, but ρ = 0 in our case)
    # Input: E_x, E_y, E_z at sampled points
    # Output: div_E at sampled points (should be close to 0)
    gauss_electric_input = np.zeros((sample_size, 3))
    gauss_electric_output = np.zeros(sample_size)
    
    for idx in range(sample_size):
        i, j, k, l = i_indices[idx], j_indices[idx], k_indices[idx], l_indices[idx]
        gauss_electric_input[idx, 0] = E_x[i, j, k, l]
        gauss_electric_input[idx, 1] = E_y[i, j, k, l]
        gauss_electric_input[idx, 2] = E_z[i, j, k, l]
        gauss_electric_output[idx] = div_E[i, j, k, l]
    
    # Prepare data for Gauss's law for magnetic field (∇·B = 0)
    # Input: B_x, B_y, B_z at sampled points
    # Output: div_B at sampled points (should be 0)
    gauss_magnetic_input = np.zeros((sample_size, 3))
    gauss_magnetic_output = np.zeros(sample_size)
    
    for idx in range(sample_size):
        i, j, k, l = i_indices[idx], j_indices[idx], k_indices[idx], l_indices[idx]
        gauss_magnetic_input[idx, 0] = B_x[i, j, k, l]
        gauss_magnetic_input[idx, 1] = B_y[i, j, k, l]
        gauss_magnetic_input[idx, 2] = B_z[i, j, k, l]
        gauss_magnetic_output[idx] = div_B[i, j, k, l]
    
    # Prepare data for Faraday's law (∇×E = -∂B/∂t)
    # Input: curl_E_x, curl_E_y, curl_E_z at sampled points
    # Output: -dBx_dt, -dBy_dt, -dBz_dt at sampled points
    faraday_input = np.zeros((sample_size, 3))
    faraday_output = np.zeros((sample_size, 3))
    
    for idx in range(sample_size):
        i, j, k, l = i_indices[idx], j_indices[idx], k_indices[idx], l_indices[idx]
        faraday_input[idx, 0] = curl_E_x[i, j, k, l]
        faraday_input[idx, 1] = curl_E_y[i, j, k, l]
        faraday_input[idx, 2] = curl_E_z[i, j, k, l]
        faraday_output[idx, 0] = -dBx_dt[i, j, k, l]
        faraday_output[idx, 1] = -dBy_dt[i, j, k, l]
        faraday_output[idx, 2] = -dBz_dt[i, j, k, l]
    
    # Prepare data for Ampere's law (∇×B = μ₀J + μ₀ε₀∂E/∂t, but J = 0 in our case)
    # Input: curl_B_x, curl_B_y, curl_B_z at sampled points
    # Output: dEx_dt, dEy_dt, dEz_dt at sampled points (scaled by c² = 1 in natural units)
    ampere_input = np.zeros((sample_size, 3))
    ampere_output = np.zeros((sample_size, 3))
    
    for idx in range(sample_size):
        i, j, k, l = i_indices[idx], j_indices[idx], k_indices[idx], l_indices[idx]
        ampere_input[idx, 0] = curl_B_x[i, j, k, l]
        ampere_input[idx, 1] = curl_B_y[i, j, k, l]
        ampere_input[idx, 2] = curl_B_z[i, j, k, l]
        ampere_output[idx, 0] = dEx_dt[i, j, k, l]
        ampere_output[idx, 1] = dEy_dt[i, j, k, l]
        ampere_output[idx, 2] = dEz_dt[i, j, k, l]
    
    return {
        'gauss_electric': (gauss_electric_input, gauss_electric_output),
        'gauss_magnetic': (gauss_magnetic_input, gauss_magnetic_output),
        'faraday': (faraday_input, faraday_output),
        'ampere': (ampere_input, ampere_output)
    }