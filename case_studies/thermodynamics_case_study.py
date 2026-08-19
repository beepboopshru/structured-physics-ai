# Case Study 7: Thermodynamics
# Demonstrates discovering thermodynamic laws from temperature and energy data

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


def generate_thermodynamic_data(num_points: int = 200, noise_level: float = 0.02) -> pd.DataFrame:
    """Generate synthetic thermodynamic data for an ideal gas
    
    Args:
        num_points: Number of data points to generate
        noise_level: Level of noise to add to the data
        
    Returns:
        DataFrame with thermodynamic variables
    """
    # Generate random pressure, volume, and temperature values
    # For an ideal gas: PV = nRT
    n = 1.0  # Number of moles
    R = 8.314  # Gas constant (J/mol·K)
    
    # Generate random values for pressure and volume
    P = np.linspace(1.0, 10.0, num_points) + np.random.normal(0, 0.1, num_points)
    V = np.linspace(0.1, 1.0, num_points) + np.random.normal(0, 0.01, num_points)
    
    # Calculate temperature from ideal gas law
    T = (P * V) / (n * R)
    
    # Calculate internal energy (U = 3/2 * nRT for monatomic ideal gas)
    U = 1.5 * n * R * T
    
    # Calculate entropy (S = nR * ln(V) + constant for isothermal process)
    S = n * R * np.log(V) + 10.0  # Adding a constant offset
    
    # Add noise to the data
    T += np.random.normal(0, noise_level * np.mean(T), num_points)
    U += np.random.normal(0, noise_level * np.mean(U), num_points)
    S += np.random.normal(0, noise_level * np.mean(S), num_points)
    
    # Calculate work and heat for small changes
    dV = np.zeros(num_points)
    dT = np.zeros(num_points)
    W = np.zeros(num_points)  # Work
    Q = np.zeros(num_points)  # Heat
    
    for i in range(1, num_points):
        dV[i] = V[i] - V[i-1]
        dT[i] = T[i] - T[i-1]
        
        # Work done: W = -P*dV
        W[i] = -P[i] * dV[i]
        
        # Heat added: Q = dU + W (first law of thermodynamics)
        dU = U[i] - U[i-1]
        Q[i] = dU + W[i]
    
    # Create DataFrame
    df = pd.DataFrame({
        'pressure': P,
        'volume': V,
        'temperature': T,
        'internal_energy': U,
        'entropy': S,
        'work': W,
        'heat': Q
    })
    
    return df


def discover_ideal_gas_law(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the ideal gas law (PV = nRT) using symbolic regression
    
    Args:
        df: DataFrame with thermodynamic data
        
    Returns:
        Dictionary with discovery results
    """
    # Extract relevant variables
    P = df['pressure'].values
    V = df['volume'].values
    T = df['temperature'].values
    
    # Prepare data for symbolic regression
    X = np.column_stack((P, V))
    y = T
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=[]
    )
    
    # Fit the model to discover the equation
    variable_names = ['P', 'V']  # Pressure and volume
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def discover_first_law(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the first law of thermodynamics (dU = Q - W) using symbolic regression
    
    Args:
        df: DataFrame with thermodynamic data
        
    Returns:
        Dictionary with discovery results
    """
    # Extract relevant variables
    U = df['internal_energy'].values
    Q = df['heat'].values
    W = df['work'].values
    
    # Calculate changes in internal energy
    dU = np.zeros_like(U)
    for i in range(1, len(U)):
        dU[i] = U[i] - U[i-1]
    
    # Remove the first point (which has no change)
    dU = dU[1:]
    Q = Q[1:]
    W = W[1:]
    
    # Prepare data for symbolic regression
    X = np.column_stack((Q, W))
    y = dU
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[]
    )
    
    # Fit the model to discover the equation
    variable_names = ['Q', 'W']  # Heat and work
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def discover_second_law(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the relationship between entropy and heat (dS ≥ dQ/T) using data analysis
    
    Args:
        df: DataFrame with thermodynamic data
        
    Returns:
        Dictionary with discovery results
    """
    # Extract relevant variables
    S = df['entropy'].values
    Q = df['heat'].values
    T = df['temperature'].values
    
    # Calculate changes in entropy
    dS = np.zeros_like(S)
    for i in range(1, len(S)):
        dS[i] = S[i] - S[i-1]
    
    # Calculate dQ/T
    dQ_over_T = np.zeros_like(Q)
    for i in range(1, len(Q)):
        # Use average temperature for the interval
        T_avg = (T[i] + T[i-1]) / 2
        dQ_over_T[i] = Q[i] / T_avg
    
    # Remove the first point (which has no change)
    dS = dS[1:]
    dQ_over_T = dQ_over_T[1:]
    
    # Check if dS ≥ dQ/T (second law)
    is_valid = dS >= dQ_over_T
    validity_percentage = np.mean(is_valid) * 100
    
    # Calculate correlation between dS and dQ/T
    correlation = np.corrcoef(dS, dQ_over_T)[0, 1]
    
    # For reversible processes, dS = dQ/T
    # Calculate the average ratio dS/(dQ/T) which should be close to 1
    # Avoid division by zero
    valid_indices = np.abs(dQ_over_T) > 1e-10
    ratio = dS[valid_indices] / dQ_over_T[valid_indices]
    avg_ratio = np.mean(ratio)
    
    return {
        "status": "success",
        "validity_percentage": validity_percentage,
        "correlation": correlation,
        "average_ratio": avg_ratio,
        "is_second_law_valid": validity_percentage > 95  # Require 95% validity
    }


def validate_thermodynamic_laws(ideal_gas_result: Dict[str, Any],
                              first_law_result: Dict[str, Any],
                              second_law_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the discovered thermodynamic laws
    
    Args:
        ideal_gas_result: Results from ideal gas law discovery
        first_law_result: Results from first law discovery
        second_law_result: Results from second law discovery
        
    Returns:
        Dictionary with validation results
    """
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    try:
        # Validate ideal gas law
        if ideal_gas_result["status"] == "success":
            best_equation = ideal_gas_result["best_equation"]
            ideal_gas_eq_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            P, V = sp.symbols('P V')
            discovered_expr = sp.sympify(ideal_gas_eq_str)
            
            # Ground truth for ideal gas law: T = PV/(nR)
            # With n=1 and R=8.314, we get T = PV/8.314
            ground_truth = P * V / 8.314
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                ideal_gas_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                P_vals = np.linspace(1.0, 10.0, test_points)
                V_vals = np.linspace(0.1, 1.0, test_points)
                
                # Create a grid of test points
                P_grid, V_grid = np.meshgrid(P_vals, V_vals)
                PV_pairs = np.column_stack((P_grid.flatten(), V_grid.flatten()))
                
                # Evaluate both expressions at test points
                discovered_func = sp.lambdify((P, V), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((P, V), ground_truth_simplified, 'numpy')
                
                discovered_values = discovered_func(PV_pairs[:, 0], PV_pairs[:, 1])
                ground_truth_values = ground_truth_func(PV_pairs[:, 0], PV_pairs[:, 1])
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values))
                normalized_rmse = rmse / max_val
                ideal_gas_similarity = 1.0 - normalized_rmse
                
                # Clip to 0-1 range
                ideal_gas_similarity = max(0.0, min(1.0, ideal_gas_similarity))
        else:
            ideal_gas_similarity = 0.0
        
        # Validate first law of thermodynamics
        if first_law_result["status"] == "success":
            best_equation = first_law_result["best_equation"]
            first_law_eq_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            Q, W = sp.symbols('Q W')
            discovered_expr = sp.sympify(first_law_eq_str)
            
            # Ground truth for first law: dU = Q - W
            ground_truth = Q - W
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                first_law_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                Q_vals = np.linspace(-10.0, 10.0, test_points)
                W_vals = np.linspace(-10.0, 10.0, test_points)
                
                # Create a grid of test points
                Q_grid, W_grid = np.meshgrid(Q_vals, W_vals)
                QW_pairs = np.column_stack((Q_grid.flatten(), W_grid.flatten()))
                
                # Evaluate both expressions at test points
                discovered_func = sp.lambdify((Q, W), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((Q, W), ground_truth_simplified, 'numpy')
                
                discovered_values = discovered_func(QW_pairs[:, 0], QW_pairs[:, 1])
                ground_truth_values = ground_truth_func(QW_pairs[:, 0], QW_pairs[:, 1])
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values