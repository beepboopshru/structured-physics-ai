# Case Study 4: Planetary Motion
# Demonstrates discovering Kepler's laws from orbital data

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


def generate_planetary_data(num_points: int = 1000, noise_level: float = 0.01) -> pd.DataFrame:
    """Generate synthetic planetary orbital data following Kepler's laws
    
    Args:
        num_points: Number of data points to generate
        noise_level: Level of noise to add to the data
        
    Returns:
        DataFrame with orbital data (time, radius, angle, angular_velocity)
    """
    # Parameters for an elliptical orbit
    a = 1.0  # semi-major axis
    e = 0.2  # eccentricity
    period = 2 * np.pi * np.sqrt(a**3)  # Kepler's third law with GM=1
    
    # Generate time points
    time = np.linspace(0, period, num_points)
    
    # Solve Kepler's equation to get eccentric anomaly (E)
    # M = E - e*sin(E) where M is mean anomaly
    mean_anomaly = 2 * np.pi * time / period
    eccentric_anomaly = np.zeros_like(mean_anomaly)
    
    # Iterative solution to Kepler's equation
    for i, M in enumerate(mean_anomaly):
        E = M  # Initial guess
        for _ in range(10):  # Usually converges quickly
            E = M + e * np.sin(E)
        eccentric_anomaly[i] = E
    
    # Calculate true anomaly (angle)
    angle = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(eccentric_anomaly / 2),
                          np.sqrt(1 - e) * np.cos(eccentric_anomaly / 2))
    
    # Calculate radius
    radius = a * (1 - e * np.cos(eccentric_anomaly))
    
    # Calculate angular velocity (dθ/dt)
    # Using the fact that r²θ̇ = h (constant) from conservation of angular momentum
    h = np.sqrt(a * (1 - e**2))  # Specific angular momentum
    angular_velocity = h / radius**2
    
    # Add noise to the data
    radius += np.random.normal(0, noise_level * np.mean(radius), num_points)
    angular_velocity += np.random.normal(0, noise_level * np.mean(angular_velocity), num_points)
    
    # Create DataFrame
    df = pd.DataFrame({
        'time': time,
        'radius': radius,
        'angle': angle,
        'angular_velocity': angular_velocity
    })
    
    return df


def discover_keplers_second_law(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover Kepler's second law (conservation of angular momentum)
    
    Kepler's second law: r²θ̇ = h (constant)
    We'll use radius and angular velocity to verify this relationship
    """
    # Extract radius and angular velocity
    radius = df['radius'].values
    angular_velocity = df['angular_velocity'].values
    
    # Calculate r²θ̇ (should be constant)
    angular_momentum = radius**2 * angular_velocity
    
    # Calculate mean and standard deviation
    mean_angular_momentum = np.mean(angular_momentum)
    std_angular_momentum = np.std(angular_momentum)
    relative_std = std_angular_momentum / mean_angular_momentum
    
    # Check if angular momentum is approximately constant
    is_constant = relative_std < 0.05  # 5% threshold
    
    return {
        "status": "success",
        "mean_angular_momentum": float(mean_angular_momentum),
        "std_angular_momentum": float(std_angular_momentum),
        "relative_std": float(relative_std),
        "is_constant": bool(is_constant),
        "confidence": float(max(0, 1 - relative_std))
    }


def discover_keplers_third_law(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover Kepler's third law using symbolic regression
    
    Kepler's third law: T² ∝ a³ (or T²/a³ = constant)
    We'll generate data for multiple orbits and discover this relationship
    """
    # Generate data for multiple orbits with different semi-major axes
    semi_major_axes = np.linspace(0.5, 2.0, 10)
    periods = []
    
    for a in semi_major_axes:
        # Calculate period using Kepler's third law (with GM=1)
        period = 2 * np.pi * np.sqrt(a**3)
        periods.append(period)
    
    # Create data for symbolic regression
    X = semi_major_axes.reshape(-1, 1)
    y = np.array(periods)
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["sqrt"]
    )
    
    # Fit the model to discover the equation
    variable_names = ['a']  # semi-major axis
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def validate_keplers_laws(second_law_result: Dict[str, Any], 
                        third_law_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the discovered Kepler's laws against known physics"""
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    try:
        # Validate Kepler's second law
        second_law_valid = second_law_result["is_constant"]
        second_law_confidence = second_law_result["confidence"]
        
        # Validate Kepler's third law
        if third_law_result["status"] == "success":
            best_equation = third_law_result["best_equation"]
            equation_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            a = sp.symbols('a')
            discovered_expr = sp.sympify(equation_str)
            
            # Ground truth for Kepler's third law: T = 2π√(a³)
            ground_truth = 2 * sp.pi * sp.sqrt(a**3)
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                a_vals = np.linspace(0.5, 2.0, test_points)
                
                # Evaluate both expressions at test points
                discovered_func = sp.lambdify((a), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((a), ground_truth_simplified, 'numpy')
                
                # Calculate values
                discovered_values = discovered_func(a_vals)
                ground_truth_values = ground_truth_func(a_vals)
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values))
                normalized_rmse = rmse / max_val
                similarity = 1.0 - normalized_rmse
                
                # Clip to 0-1 range
                similarity = max(0.0, min(1.0, similarity))
            
            third_law_valid = is_equivalent or similarity > 0.9
            third_law_confidence = similarity
        else:
            third_law_valid = False
            third_law_confidence = 0.0
        
        # Overall validation
        overall_valid = second_law_valid and third_law_valid
        overall_confidence = (second_law_confidence + third_law_confidence) / 2
        
        return {
            "status": "success",
            "second_law_valid": second_law_valid,
            "second_law_confidence": second_law_confidence,
            "third_law_valid": third_law_valid,
            "third_law_confidence": third_law_confidence,
            "overall_valid": overall_valid,
            "overall_confidence": overall_confidence,
            "overall_confidence_percentage": f"{overall_confidence * 100:.1f}%"
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(df: pd.DataFrame, 
                     second_law_result: Dict[str, Any],
                     third_law_result: Dict[str, Any],
                     validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the Kepler's laws discovery"""
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot the orbit in polar coordinates
    axs[0, 0].plot(df['angle'], df['radius'])
    axs[0, 0].set_title('Orbit in Polar Coordinates')
    axs[0, 0].set_xlabel('Angle (radians)')
    axs[0, 0].set_ylabel('Radius')
    
    # Plot the orbit in Cartesian coordinates
    x = df['radius'] * np.cos(df['angle'])
    y = df['radius'] * np.sin(df['angle'])
    axs[0, 1].plot(x, y)
    axs[0, 1].set_title('Orbit in Cartesian Coordinates')
    axs[0, 1].set_xlabel('x')
    axs[0, 1].set_ylabel('y')
    axs[0, 1].set_aspect('equal')
    
    # Plot angular momentum over time (Kepler's second law)
    angular_momentum = df['radius']**2 * df['angular_velocity']
    axs[1, 0].plot(df['time'], angular_momentum)
    axs[1, 0].axhline(y=second_law_result['mean_angular_momentum'], color='r', linestyle='--')
    axs[1, 0].set_title('Angular Momentum vs Time (Kepler\'s Second Law)')
    axs[1, 0].set_xlabel('Time')
    axs[1, 0].set_ylabel('Angular Momentum (r²θ̇)')
    
    # Plot period vs semi-major axis (Kepler's third law)
    if third_law_result["status"] == "success":
        # Generate data for multiple orbits with different semi-major axes
        a_vals = np.linspace(0.5, 2.0, 100)
        
        # Calculate periods using Kepler's third law (ground truth)
        periods_true = 2 * np.pi * np.sqrt(a_vals**3)
        
        # Calculate periods using discovered equation
        best_equation = third_law_result["best_equation"]
        equation_str = best_equation["expression"]
        a = sp.symbols('a')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((a), discovered_expr, 'numpy')
        periods_discovered = discovered_func(a_vals)
        
        axs[1, 1].plot(a_vals, periods_true, 'b-', label='Ground Truth')
        axs[1, 1].plot(a_vals, periods_discovered, 'r--', label='Discovered')
        axs[1, 1].set_title('Period vs Semi-major Axis (Kepler\'s Third Law)')
        axs[1, 1].set_xlabel('Semi-major Axis (a)')
        axs[1, 1].set_ylabel('Period (T)')
        axs[1, 1].legend()
    
    # Add text with validation results
    fig.text(0.5, 0.01, 
             f"Kepler's Second Law Valid: {validation_results['second_law_valid']} "
             f"(Confidence: {validation_results['second_law_confidence']:.2f})\n"
             f"Kepler's Third Law Valid: {validation_results['third_law_valid']} "
             f"(Confidence: {validation_results['third_law_confidence']:.2f})\n"
             f"Overall Confidence: {validation_results['overall_confidence_percentage']}",
             ha='center', fontsize=12)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def main():
    # Generate synthetic planetary data
    print("Generating synthetic planetary orbital data...")
    df = generate_planetary_data(num_points=1000, noise_level=0.01)
    
    # Save the generated data
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated'
    )
    os.makedirs(data_dir, exist_ok=True)
    data_path = os.path.join(data_dir, 'planetary_orbit.csv')
    df.to_csv(data_path, index=False)
    print(f"Planetary data saved to {data_path}")
    
    # Discover Kepler's second law
    print("\nDiscovering Kepler's second law (conservation of angular momentum)...")
    second_law_result = discover_keplers_second_law(df)
    
    if second_law_result["status"] == "success":
        print(f"Mean Angular Momentum: {second_law_result['mean_angular_momentum']:.6f}")
        print(f"Standard Deviation: {second_law_result['std_angular_momentum']:.6f}")
        print(f"Relative Standard Deviation: {second_law_result['relative_std']:.6f}")
        print(f"Is Angular Momentum Constant? {second_law_result['is_constant']}")
        print(f"Confidence: {second_law_result['confidence']:.2f}")
        
        # Discover Kepler's third law
        print("\nDiscovering Kepler's third law (relationship between period and semi-major axis)...")
        third_law_result = discover_keplers_third_law(df)
        
        if third_law_result["status"] == "success":
            # Get the best equation
            best_equation = third_law_result["best_equation"]
            equation_str = best_equation["expression"]
            print(f"\nDiscovered Equation: {equation_str}")
            print(f"Latex form: {best_equation['latex']}")
            print(f"Complexity: {best_equation['complexity']}")
            print(f"Loss: {best_equation['loss']}")
            
            # Validate the discovered laws
            print("\nValidating discovered Kepler's laws...")
            validation_results = validate_keplers_laws(second_law_result, third_law_result)
            
            if validation_results["status"] == "success":
                print(f"Kepler's Second Law Valid: {validation_results['second_law_valid']}")
                print(f"Kepler's Second Law Confidence: {validation_results['second_law_confidence']:.2f}")
                print(f"Kepler's Third Law Valid: {validation_results['third_law_valid']}")
                print(f"Kepler's Third Law Confidence: {