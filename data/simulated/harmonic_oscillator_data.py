# Harmonic Oscillator Data Generator
# Generates synthetic position/velocity data for a harmonic oscillator

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import os

def harmonic_oscillator(t, y, k=1.0, m=1.0):
    """
    Differential equation for a harmonic oscillator
    y[0] = position (x)
    y[1] = velocity (v)
    
    The Hamiltonian is H = 1/2 * (p^2 + x^2) where p = mv
    For m=1, this simplifies to H = 1/2 * (v^2 + x^2)
    """
    x, v = y
    dxdt = v
    dvdt = -(k/m) * x  # F = -kx = ma → a = -kx/m
    return [dxdt, dvdt]

def generate_data(t_span=(0, 10), num_points=1000, initial_state=[1.0, 0.0], 
                 k=1.0, m=1.0, noise_level=0.01, random_seed=42):
    """
    Generate synthetic data for a harmonic oscillator
    
    Args:
        t_span: Time span for simulation (start, end)
        num_points: Number of data points to generate
        initial_state: Initial [position, velocity]
        k: Spring constant
        m: Mass
        noise_level: Standard deviation of Gaussian noise to add
        random_seed: Random seed for reproducibility
        
    Returns:
        DataFrame with time, position, velocity, momentum, and Hamiltonian
    """
    np.random.seed(random_seed)
    
    # Generate time points
    t = np.linspace(t_span[0], t_span[1], num_points)
    
    # Solve the differential equation
    solution = solve_ivp(
        lambda t, y: harmonic_oscillator(t, y, k, m),
        t_span,
        initial_state,
        t_eval=t,
        method='RK45',
        rtol=1e-8
    )
    
    # Extract position and velocity
    x = solution.y[0]
    v = solution.y[1]
    
    # Add some noise to simulate measurement errors
    x_noisy = x + np.random.normal(0, noise_level, size=len(x))
    v_noisy = v + np.random.normal(0, noise_level, size=len(v))
    
    # Calculate momentum (p = mv) and Hamiltonian (H = 1/2(p^2 + x^2))
    p = m * v_noisy
    hamiltonian = 0.5 * (p**2 + k * x_noisy**2)
    
    # Create DataFrame
    df = pd.DataFrame({
        'time': t,
        'position': x_noisy,
        'velocity': v_noisy,
        'momentum': p,
        'hamiltonian': hamiltonian
    })
    
    return df

def plot_data(df, save_path=None):
    """
    Plot the generated data
    
    Args:
        df: DataFrame with time, position, velocity, momentum, and Hamiltonian
        save_path: Path to save the plot (optional)
    """
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # Plot position and velocity
    axs[0].plot(df['time'], df['position'], label='Position (x)')
    axs[0].plot(df['time'], df['velocity'], label='Velocity (v)')
    axs[0].set_ylabel('Value')
    axs[0].legend()
    axs[0].set_title('Harmonic Oscillator: Position and Velocity')
    
    # Plot phase space (position vs. velocity)
    axs[1].plot(df['position'], df['velocity'])
    axs[1].set_xlabel('Position (x)')
    axs[1].set_ylabel('Velocity (v)')
    axs[1].set_title('Phase Space')
    
    # Plot Hamiltonian (should be conserved)
    axs[2].plot(df['time'], df['hamiltonian'])
    axs[2].set_xlabel('Time')
    axs[2].set_ylabel('Hamiltonian')
    axs[2].set_title('Hamiltonian (Energy) Over Time')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    return fig

def save_data(df, file_path):
    """
    Save the generated data to a CSV file
    
    Args:
        df: DataFrame with time, position, velocity, momentum, and Hamiltonian
        file_path: Path to save the CSV file
    """
    df.to_csv(file_path, index=False)
    print(f"Data saved to {file_path}")

def main():
    # Generate data
    data = generate_data(t_span=(0, 20), num_points=500, initial_state=[1.0, 0.0])
    
    # Save data
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    save_data(data, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'harmonic_oscillator.csv'))
    
    # Plot data
    plot_data(data, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'harmonic_oscillator_plot.png'))

if __name__ == "__main__":
    main()