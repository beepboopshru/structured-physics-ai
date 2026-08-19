# StructuredPhysicsAI Case Studies

This directory contains a collection of case studies demonstrating the capabilities of the StructuredPhysicsAI system to discover physical laws from data. Each case study focuses on a different area of physics and showcases how the system can use various techniques like symbolic regression, neural PDEs, and causal discovery to rediscover known physics equations.

## Case Study 1: Harmonic Oscillator

**Overview**: Demonstrates discovering the Hamiltonian equation H = 1/2(p² + x²) from position/velocity data of a harmonic oscillator.

**Techniques**: Symbolic regression

**Key Results**: The system successfully discovers the Hamiltonian with high accuracy, validating the core capability of the system to find interpretable physics equations from data.

## Case Study 2: Pendulum Motion

**Overview**: Discovers the pendulum equation of motion d²θ/dt² = -(g/L)sin(θ) from angle/velocity/acceleration data.

**Techniques**: Symbolic regression

**Key Results**: The system identifies the nonlinear relationship between angle and acceleration, demonstrating its ability to handle trigonometric functions in physical laws.

## Case Study 3: Quantum Mechanics

**Overview**: Analyzes quantum state evolution data to discover quantum mechanical principles and Hamiltonian terms.

**Techniques**: Quantum validation, frequency analysis

**Key Results**: The system verifies fundamental quantum principles like probability conservation, unitary evolution, and entanglement from two-qubit system data.

## Case Study 4: Planetary Motion

**Overview**: Discovers Kepler's laws of planetary motion from orbital data.

**Techniques**: Symbolic regression, conservation law analysis

**Key Results**: The system identifies both Kepler's second law (conservation of angular momentum) and third law (relationship between orbital period and semi-major axis).

## Case Study 5: Fluid Dynamics

**Overview**: Discovers the Navier-Stokes equations from fluid flow data in a lid-driven cavity.

**Techniques**: Neural PDE discovery

**Key Results**: The system identifies the key components of the Navier-Stokes equations, including continuity, momentum, and viscosity terms.

## Case Study 6: Electromagnetic Fields

**Overview**: Discovers Maxwell's equations from electromagnetic field data.

**Techniques**: Derivative analysis, neural PDE discovery

**Key Results**: The system identifies the relationships between electric and magnetic fields, including Faraday's law and Ampere's law.

## Case Study 7: Thermodynamics

**Overview**: Discovers thermodynamic laws from temperature, pressure, volume, and energy data.

**Techniques**: Symbolic regression, data analysis

**Key Results**: The system identifies the ideal gas law (PV = nRT) and the first law of thermodynamics (dU = Q - W).

## Case Study 8: Relativistic Mechanics

**Overview**: Discovers special relativity principles from relativistic particle motion data.

**Techniques**: Symbolic regression

**Key Results**: The system identifies the mass-velocity relation (m = m₀/√(1-v²/c²)) and the energy-momentum relation (E² = (pc)² + (m₀c²)²).

## Case Study 9: Wave Mechanics

**Overview**: Discovers the wave equation from oscillation data.

**Techniques**: Symbolic regression, derivative analysis

**Key Results**: The system identifies the wave equation (∂²u/∂t² = c² * ∂²u/∂x²) and estimates the wave speed.

## Running the Case Studies

Each case study can be run independently by executing its Python script. For example:

```bash
python harmonic_oscillator_case_study.py
```

The case studies will generate visualizations and output the discovered equations along with validation metrics comparing them to the known ground truth.

## Data Sources

The case studies use a combination of:

1. Simulated data generated within the case study scripts
2. Pre-generated data stored in the `data/simulated` directory
3. Experimental data stored in the `data/experimental` directory

## Extending with New Case Studies

To create a new case study, use the existing ones as templates. A typical case study includes:

1. Data generation or loading
2. Hypothesis generation using symbolic regression or neural PDEs
3. Validation against known physics
4. Visualization of results