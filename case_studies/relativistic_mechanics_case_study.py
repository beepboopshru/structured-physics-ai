# Case Study 8: Relativistic Mechanics
# Demonstrates discovering special relativity principles from particle motion data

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


def generate_relativistic_data(num_points: int = 200, noise_level: float = 0.01) -> pd.DataFrame:
    """Generate synthetic relativistic particle motion data
    
    Args:
        num_points: Number of data points to generate
        noise_level: Level of noise to add to the data
        
    Returns:
        DataFrame with relativistic motion data
    """
    # Speed of light (in natural units)
    c = 1.0
    
    # Generate velocities from 0 to near light speed
    v = np.linspace(0, 0.99*c, num_points)
    
    # Calculate relativistic quantities
    gamma = 1.0 / np.sqrt(1.0 - (v/c)**2)  # Lorentz factor
    
    # Rest mass
    m0 = 1.0
    
    # Relativistic mass
    m_rel = m0 * gamma
    
    # Relativistic momentum
    p = m0 * v * gamma
    
    # Relativistic energy
    E = m0 * c**2 * gamma
    
    # Kinetic energy
    KE = m0 * c**2 * (gamma - 1)
    
    # Add noise to the data
    m_rel += np.random.normal(0, noise_level * np.mean(m_rel), num_points)
    p += np.random.normal(0, noise_level * np.mean(p), num_points)
    E += np.random.normal(0, noise_level * np.mean(E), num_points)
    KE += np.random.normal(0, noise_level * np.mean(KE), num_points)
    
    # Create DataFrame
    df = pd.DataFrame({
        'velocity': v,
        'gamma': gamma,
        'rel_mass': m_rel,
        'momentum': p,
        'energy': E,
        'kinetic_energy': KE
    })
    
    return df


def discover_mass_velocity_relation(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the relationship between relativistic mass and velocity
    
    For special relativity, we expect m = m0 / sqrt(1 - v²/c²)
    """
    # Extract relevant variables
    v = df['velocity'].values
    m = df['rel_mass'].values
    
    # Prepare data for symbolic regression
    X = v.reshape(-1, 1)
    y = m
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["sqrt"]
    )
    
    # Fit the model to discover the equation
    variable_names = ['v']  # velocity
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def discover_energy_momentum_relation(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the relationship between energy and momentum
    
    For special relativity, we expect E² = (pc)² + (m0c²)²
    """
    # Extract relevant variables
    p = df['momentum'].values
    E = df['energy'].values
    
    # Prepare data for symbolic regression
    X = p.reshape(-1, 1)
    y = E
    
    # Initialize the symbolic regression model
    model = SymbolicRegressionModel(
        niterations=50,
        population_size=30,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["sqrt"]
    )
    
    # Fit the model to discover the equation
    variable_names = ['p']  # momentum
    result = model.fit(X, y, variable_names=variable_names)
    
    return result


def validate_relativistic_equations(mass_velocity_result: Dict[str, Any],
                                  energy_momentum_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the discovered relativistic equations
    
    Args:
        mass_velocity_result: Results from mass-velocity relation discovery
        energy_momentum_result: Results from energy-momentum relation discovery
        
    Returns:
        Dictionary with validation results
    """
    # Initialize the analytic checks validator
    validator = AnalyticChecksValidator()
    
    try:
        # Validate mass-velocity relation
        if mass_velocity_result["status"] == "success":
            best_equation = mass_velocity_result["best_equation"]
            mass_velocity_eq_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            v = sp.symbols('v')
            discovered_expr = sp.sympify(mass_velocity_eq_str)
            
            # Ground truth for relativistic mass: m = m0 / sqrt(1 - v²/c²)
            # With m0=1 and c=1, we get m = 1 / sqrt(1 - v²)
            ground_truth = 1.0 / sp.sqrt(1.0 - v**2)
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                mass_velocity_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                v_vals = np.linspace(0, 0.99, test_points)
                
                # Evaluate both expressions at test points
                discovered_func = sp.lambdify((v), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((v), ground_truth_simplified, 'numpy')
                
                discovered_values = discovered_func(v_vals)
                ground_truth_values = ground_truth_func(v_vals)
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values))
                normalized_rmse = rmse / max_val
                mass_velocity_similarity = 1.0 - normalized_rmse
                
                # Clip to 0-1 range
                mass_velocity_similarity = max(0.0, min(1.0, mass_velocity_similarity))
        else:
            mass_velocity_similarity = 0.0
        
        # Validate energy-momentum relation
        if energy_momentum_result["status"] == "success":
            best_equation = energy_momentum_result["best_equation"]
            energy_momentum_eq_str = best_equation["expression"]
            
            # Convert equation string to SymPy expression
            p = sp.symbols('p')
            discovered_expr = sp.sympify(energy_momentum_eq_str)
            
            # Ground truth for energy-momentum relation: E² = (pc)² + (m0c²)²
            # With m0=1 and c=1, we get E = sqrt(p² + 1)
            ground_truth = sp.sqrt(p**2 + 1.0)
            
            # Simplify both expressions for comparison
            discovered_simplified = sp.simplify(discovered_expr)
            ground_truth_simplified = sp.simplify(ground_truth)
            
            # Check if the expressions are mathematically equivalent
            is_equivalent = sp.simplify(discovered_simplified - ground_truth_simplified) == 0
            
            # If not exactly equivalent, calculate a similarity score
            if is_equivalent:
                energy_momentum_similarity = 1.0  # 100% match
            else:
                # Generate test points to compare function values
                test_points = 100
                p_vals = np.linspace(0, 10, test_points)
                
                # Evaluate both expressions at test points
                discovered_func = sp.lambdify((p), discovered_simplified, 'numpy')
                ground_truth_func = sp.lambdify((p), ground_truth_simplified, 'numpy')
                
                discovered_values = discovered_func(p_vals)
                ground_truth_values = ground_truth_func(p_vals)
                
                # Calculate normalized RMSE as a similarity measure
                rmse = np.sqrt(np.mean((discovered_values - ground_truth_values)**2))
                max_val = np.max(np.abs(ground_truth_values))
                normalized_rmse = rmse / max_val
                energy_momentum_similarity = 1.0 - normalized_rmse
                
                # Clip to 0-1 range
                energy_momentum_similarity = max(0.0, min(1.0, energy_momentum_similarity))
        else:
            energy_momentum_similarity = 0.0
        
        # Overall validation
        overall_similarity = (mass_velocity_similarity + energy_momentum_similarity) / 2
        
        return {
            "status": "success",
            "mass_velocity_similarity": mass_velocity_similarity,
            "mass_velocity_similarity_percentage": f"{mass_velocity_similarity * 100:.1f}%",
            "energy_momentum_similarity": energy_momentum_similarity,
            "energy_momentum_similarity_percentage": f"{energy_momentum_similarity * 100:.1f}%",
            "overall_similarity": overall_similarity,
            "overall_similarity_percentage": f"{overall_similarity * 100:.1f}%"
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


def visualize_results(df: pd.DataFrame,
                     mass_velocity_result: Dict[str, Any],
                     energy_momentum_result: Dict[str, Any],
                     validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the relativistic mechanics discovery"""
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot relativistic mass vs velocity
    axs[0, 0].plot(df['velocity'], df['rel_mass'], 'bo', alpha=0.5, label='Data')
    
    if mass_velocity_result["status"] == "success":
        # Create a function from the discovered equation
        best_equation = mass_velocity_result["best_equation"]
        equation_str = best_equation["expression"]
        v = sp.symbols('v')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((v), discovered_expr, 'numpy')
        
        # Generate smooth curve for the discovered equation
        v_smooth = np.linspace(0, 0.99, 100)
        m_smooth = discovered_func(v_smooth)
        
        # Plot the discovered equation
        axs[0, 0].plot(v_smooth, m_smooth, 'r-', label='Discovered')
        
        # Plot the ground truth
        ground_truth = 1.0 / np.sqrt(1.0 - v_smooth**2)
        axs[0, 0].plot(v_smooth, ground_truth, 'g--', label='Ground Truth')
    
    axs[0, 0].set_xlabel('Velocity (v/c)')
    axs[0, 0].set_ylabel('Relativistic Mass')
    axs[0, 0].set_title('Relativistic Mass vs Velocity')
    axs[0, 0].legend()
    
    # Plot energy vs momentum
    axs[0, 1].plot(df['momentum'], df['energy'], 'bo', alpha=0.5, label='Data')
    
    if energy_momentum_result["status"] == "success":
        # Create a function from the discovered equation
        best_equation = energy_momentum_result["best_equation"]
        equation_str = best_equation["expression"]
        p = sp.symbols('p')
        discovered_expr = sp.sympify(equation_str)
        discovered_func = sp.lambdify((p), discovered_expr, 'numpy')
        
        # Generate smooth curve for the discovered equation
        p_smooth = np.linspace(0, max(df['momentum']), 100)
        E_smooth = discovered_func(p_smooth)
        
        # Plot the discovered equation
        axs[0, 1].plot(p_smooth, E_smooth, 'r-', label='Discovered')
        
        # Plot the ground truth
        ground_truth = np.sqrt(p_smooth**2 + 1.0)
        axs[0, 1].plot(p_smooth, ground_truth, 'g--', label='Ground Truth')
    
    axs[0, 1].set_xlabel('Momentum')
    axs[0, 1].set_ylabel('Energy')
    axs[0, 1].set_title('Energy vs Momentum')
    axs[0, 1].legend()
    
    # Plot Lorentz factor vs velocity
    axs[1, 0].plot(df['velocity'], df['gamma'], 'bo', alpha=0.5)
    axs[1, 0].set_xlabel('Velocity (v/c)')
    axs[1, 0].set_ylabel('Lorentz Factor (γ)')
    axs[1, 0].set_title('Lorentz Factor vs Velocity')
    
    # Display the discovered equations and validation results
    axs[1, 1].axis('off')
    
    result_text = []
    
    if mass_velocity_result["status"] == "success":
        result_text.append(f"Mass-Velocity Relation: {mass_velocity_result['best_equation']['expression']}")
        result_text.append(f"Ground Truth: m = 1/sqrt(1-v²)")
        result_text.append(f"Similarity: {validation_results['mass_velocity_similarity_percentage']}")
    
    if energy_momentum_result["status"] == "success":
        result_text.append(f"\nEnergy-Momentum Relation: {energy_momentum_result['best_equation']['expression']}")
        result_text.append(f"Ground Truth: E = sqrt(p² + 1)")
        result_text.append(f"Similarity: {validation_results['energy_momentum_similarity_percentage']}")
    
    result_text.append(f"\nOverall Similarity: {validation_results['overall_similarity_percentage']}")
    
    axs[1, 1].text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Generate synthetic relativistic data
    print("Generating synthetic relativistic motion data...")
    df = generate_relativistic_data(num_points=200, noise_level=0.01)
    
    # Save the generated data
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated'
    )
    os.makedirs(data_dir, exist_ok=True)
    data_path = os.path.join(data_dir, 'relativistic_motion.csv')
    df.to_csv(data_path, index=False)
    print(f"Relativistic data saved to {data_path}")
    
    # Discover mass-velocity relation
    print("\nDiscovering mass-velocity relation...")
    mass_velocity_result = discover_mass_velocity_relation(df)
    
    if mass_velocity_result["status"] == "success":
        # Get the best equation
        best_equation = mass_velocity_result["best_equation"]
        equation_str = best_equation["expression"]
        print(f"\nDiscovered Mass-Velocity Relation: {equation_str}")
        print(f"Latex form: {best_equation['latex']}")
        print(f"Complexity: {best_equation['complexity']}")
        print(f"Loss: {best_equation['loss']}")
        
        # Discover energy-momentum relation
        print("\nDiscovering energy-momentum relation...")
        energy_momentum_result = discover_energy_momentum_relation(df)
        
        if energy_momentum_result["status"] == "success":
            # Get the best equation
            best_equation = energy_momentum_result["best_equation"]
            equation_str = best_equation["expression"]
            print(f"\nDiscovered Energy-Momentum Relation: {equation_str}")
            print(f"Latex form: {best_equation['latex']}")
            print(f"Complexity: {best_equation['complexity']}")
            print(f"Loss: {best_equation['loss']}")
            
            # Validate the discovered equations
            print("\nValidating discovered relativistic equations...")
            validation_results = validate_relativistic_equations(
                mass_velocity_result, energy_momentum_result
            )
            
            if validation_results["status"] == "success":
                print(f"Mass-Velocity Similarity: {validation_results['mass_velocity_similarity_percentage']}")
                print(f"Energy-Momentum Similarity: {validation_results['energy_momentum_similarity_percentage']}")
                print(f"Overall Similarity: {validation_results['overall_similarity_percentage']}")
                
                # Visualize the results
                print("\nVisualizing results...")
                fig = visualize_results(df, mass_velocity_result, energy_momentum_result, validation_results)
                
                # Save the visualization
                output_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    'relativistic_mechanics_results.png'
                )
                plt.savefig(output_path)
                print(f"Results visualization saved to {output_path}")
                
                # Show the plot
                plt.show()
            else:
                print(f"Validation error: {validation_results['message']}")
        else:
            print(f"Energy-momentum discovery error: {energy_momentum_result['message']}")
    else:
        print(f"Mass-velocity discovery error: {mass_velocity_result['message']}")


if __name__ == "__main__":
    main()