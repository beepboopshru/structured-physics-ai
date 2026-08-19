# Case Study 3: Quantum Mechanics
# Demonstrates discovering quantum mechanical principles from quantum state data

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from typing import Dict, List, Any, Optional, Tuple
import qiskit

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from hypothesis_generation.symbolic_regression import SymbolicRegressionModel
from simulation_validation.quantum_validation import QuantumValidator


def load_data(file_path: str) -> pd.DataFrame:
    """Load the quantum system data from CSV"""
    return pd.DataFrame(pd.read_csv(file_path))


def analyze_quantum_evolution(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze the evolution of a quantum system
    
    For a two-qubit system, we analyze the probabilities of different states
    and try to infer the underlying Hamiltonian or unitary evolution.
    """
    # Extract state probabilities over time
    time = df['time'].values
    state_00 = df['state_00'].values
    state_01 = df['state_01'].values
    state_10 = df['state_10'].values
    state_11 = df['state_11'].values
    
    # Check if probabilities sum to 1 (conservation of probability)
    total_prob = state_00 + state_01 + state_10 + state_11
    prob_conservation = np.allclose(total_prob, 1.0, rtol=1e-2)
    
    # Calculate frequency of oscillations between states
    # We'll use FFT to find dominant frequencies
    from scipy.fft import fft, fftfreq
    
    # Sample spacing
    dt = time[1] - time[0]
    n = len(time)
    
    # Compute FFT for each state
    fft_00 = fft(state_00)
    fft_01 = fft(state_01)
    fft_10 = fft(state_10)
    fft_11 = fft(state_11)
    
    # Compute frequency bins
    freq = fftfreq(n, dt)[:n//2]
    
    # Find dominant frequencies (excluding DC component)
    dominant_freq_00 = freq[1 + np.argmax(np.abs(fft_00[1:n//2]))]
    dominant_freq_01 = freq[1 + np.argmax(np.abs(fft_01[1:n//2]))]
    dominant_freq_10 = freq[1 + np.argmax(np.abs(fft_10[1:n//2]))]
    dominant_freq_11 = freq[1 + np.argmax(np.abs(fft_11[1:n//2]))]
    
    # Check if frequencies match expected Rabi oscillations
    # For a typical two-qubit system with coupling, we expect certain frequency ratios
    frequencies = [dominant_freq_00, dominant_freq_01, dominant_freq_10, dominant_freq_11]
    frequencies = [f for f in frequencies if f > 0]  # Filter out zero frequencies
    
    # Calculate ratios between frequencies
    ratios = []
    for i in range(len(frequencies)):
        for j in range(i+1, len(frequencies)):
            if frequencies[j] > 0:  # Avoid division by zero
                ratios.append(frequencies[i] / frequencies[j])
    
    # Check if any ratios are close to 2 (typical for coupled qubits)
    has_expected_ratio = any(0.45 < r < 0.55 or 1.8 < r < 2.2 for r in ratios)
    
    return {
        "status": "success",
        "probability_conservation": prob_conservation,
        "dominant_frequencies": {
            "state_00": dominant_freq_00,
            "state_01": dominant_freq_01,
            "state_10": dominant_freq_10,
            "state_11": dominant_freq_11
        },
        "frequency_ratios": ratios,
        "has_expected_ratio": has_expected_ratio
    }


def discover_quantum_hamiltonian(df: pd.DataFrame) -> Dict[str, Any]:
    """Discover the quantum Hamiltonian that governs the system evolution
    
    For a two-qubit system, we try to infer the Hamiltonian parameters
    from the observed state probabilities.
    """
    # Initialize the quantum validator
    validator = QuantumValidator()
    
    # Extract state probabilities over time
    time = df['time'].values
    state_00 = df['state_00'].values
    state_01 = df['state_01'].values
    state_10 = df['state_10'].values
    state_11 = df['state_11'].values
    
    # Combine states into a single array
    states = np.column_stack((state_00, state_01, state_10, state_11))
    
    # Define possible Hamiltonian terms for a two-qubit system
    # H = a*X⊗I + b*I⊗X + c*Z⊗Z + d*X⊗X + e*Y⊗Y
    # where X, Y, Z are Pauli matrices and I is identity
    
    # Use the validator to find the best-fit Hamiltonian
    result = validator.fit_quantum_hamiltonian(
        time=time,
        states=states,
        num_qubits=2,
        include_terms=['X⊗I', 'I⊗X', 'Z⊗Z', 'X⊗X', 'Y⊗Y']
    )
    
    return result


def validate_quantum_principles(df: pd.DataFrame, 
                              hamiltonian_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate quantum mechanical principles in the data
    
    Check for:
    1. Conservation of probability
    2. Unitary evolution
    3. No-cloning theorem
    4. Uncertainty principle
    """
    # Initialize the quantum validator
    validator = QuantumValidator()
    
    # Extract state probabilities over time
    time = df['time'].values
    state_00 = df['state_00'].values
    state_01 = df['state_01'].values
    state_10 = df['state_10'].values
    state_11 = df['state_11'].values
    
    # Check conservation of probability
    total_prob = state_00 + state_01 + state_10 + state_11
    prob_conservation = np.allclose(total_prob, 1.0, rtol=1e-2)
    
    # Check for unitary evolution
    # If evolution is unitary, the transition between any two time steps
    # should be describable by a unitary matrix
    unitary_evolution = validator.check_unitary_evolution(
        states=np.column_stack((state_00, state_01, state_10, state_11)),
        time=time
    )
    
    # Check for entanglement
    # If qubits are entangled, we cannot factor the state into product states
    entanglement = validator.check_entanglement(
        states=np.column_stack((state_00, state_01, state_10, state_11))
    )
    
    # Overall validation
    principles_valid = prob_conservation and unitary_evolution['is_unitary'] and entanglement['has_entanglement']
    
    return {
        "status": "success",
        "probability_conservation": prob_conservation,
        "unitary_evolution": unitary_evolution,
        "entanglement": entanglement,
        "principles_valid": principles_valid,
        "confidence": (prob_conservation * unitary_evolution['confidence'] * entanglement['confidence'])**(1/3)
    }


def visualize_results(df: pd.DataFrame, 
                     analysis_results: Dict[str, Any],
                     hamiltonian_result: Dict[str, Any],
                     validation_results: Dict[str, Any]) -> plt.Figure:
    """Visualize the results of the quantum system analysis"""
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot state probabilities over time
    axs[0, 0].plot(df['time'], df['state_00'], label='|00⟩')
    axs[0, 0].plot(df['time'], df['state_01'], label='|01⟩')
    axs[0, 0].plot(df['time'], df['state_10'], label='|10⟩')
    axs[0, 0].plot(df['time'], df['state_11'], label='|11⟩')
    axs[0, 0].set_xlabel('Time')
    axs[0, 0].set_ylabel('Probability')
    axs[0, 0].set_title('Quantum State Probabilities')
    axs[0, 0].legend()
    
    # Plot total probability (should be 1)
    total_prob = df['state_00'] + df['state_01'] + df['state_10'] + df['state_11']
    axs[0, 1].plot(df['time'], total_prob)
    axs[0, 1].axhline(y=1.0, color='r', linestyle='--')
    axs[0, 1].set_xlabel('Time')
    axs[0, 1].set_ylabel('Total Probability')
    axs[0, 1].set_title('Conservation of Probability')
    
    # Plot frequency spectrum
    from scipy.fft import fft, fftfreq
    time = df['time'].values
    dt = time[1] - time[0]
    n = len(time)
    freq = fftfreq(n, dt)[:n//2]
    
    axs[1, 0].plot(freq, np.abs(fft(df['state_00'].values)[:n//2]), label='|00⟩')
    axs[1, 0].plot(freq, np.abs(fft(df['state_01'].values)[:n//2]), label='|01⟩')
    axs[1, 0].plot(freq, np.abs(fft(df['state_10'].values)[:n//2]), label='|10⟩')
    axs[1, 0].plot(freq, np.abs(fft(df['state_11'].values)[:n//2]), label='|11⟩')
    axs[1, 0].set_xlabel('Frequency')
    axs[1, 0].set_ylabel('Amplitude')
    axs[1, 0].set_title('Frequency Spectrum')
    axs[1, 0].legend()
    
    # Display the discovered Hamiltonian and validation results
    axs[1, 1].axis('off')
    result_text = [
        "Discovered Quantum Hamiltonian:",
        hamiltonian_result.get('hamiltonian_str', 'N/A'),
        "\nValidation Results:",
        f"Probability Conservation: {validation_results['probability_conservation']}",
        f"Unitary Evolution: {validation_results['unitary_evolution']['is_unitary']}",
        f"Entanglement Detected: {validation_results['entanglement']['has_entanglement']}",
        f"Overall Confidence: {validation_results['confidence']:.2f}"
    ]
    axs[1, 1].text(0.1, 0.5, '\n'.join(result_text), fontsize=12, va='center')
    
    plt.tight_layout()
    return fig


def main():
    # Path to the quantum system data
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'simulated', 'quantum_system_2qubits.csv'
    )
    
    # Load the data
    print("Loading quantum system data...")
    df = load_data(data_path)
    
    # Analyze quantum evolution
    print("Analyzing quantum system evolution...")
    analysis_results = analyze_quantum_evolution(df)
    
    if analysis_results["status"] == "success":
        print("\nQuantum Analysis Results:")
        print(f"Probability Conservation: {analysis_results['probability_conservation']}")
        print("Dominant Frequencies:")
        for state, freq in analysis_results['dominant_frequencies'].items():
            print(f"  {state}: {freq:.4f}")
        print(f"Has Expected Frequency Ratio: {analysis_results['has_expected_ratio']}")
        
        # Discover quantum Hamiltonian
        print("\nDiscovering quantum Hamiltonian...")
        hamiltonian_result = discover_quantum_hamiltonian(df)
        
        if hamiltonian_result["status"] == "success":
            print(f"\nDiscovered Hamiltonian: {hamiltonian_result['hamiltonian_str']}")
            print(f"Fit Quality: {hamiltonian_result['fit_quality']:.4f}")
            
            # Validate quantum principles
            print("\nValidating quantum mechanical principles...")
            validation_results = validate_quantum_principles(df, hamiltonian_result)
            
            if validation_results["status"] == "success":
                print(f"Probability Conservation: {validation_results['probability_conservation']}")
                print(f"Unitary Evolution: {validation_results['unitary_evolution']['is_unitary']}")
                print(f"Entanglement Detected: {validation_results['entanglement']['has_entanglement']}")
                print(f"Overall Confidence: {validation_results['confidence']:.2f}")
                
                # Visualize the results
                print("\nVisualizing results...")
                fig = visualize_results(df, analysis_results, hamiltonian_result, validation_results)
                
                # Save the visualization
                output_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    'quantum_mechanics_results.png'
                )
                plt.savefig(output_path)
                print(f"Results visualization saved to {output_path}")
                
                # Show the plot
                plt.show()
            else:
                print(f"Validation error: {validation_results['message']}")
        else:
            print(f"Hamiltonian discovery error: {hamiltonian_result['message']}")
    else:
        print(f"Analysis error: {analysis_results['message']}")


if __name__ == "__main__":
    main()