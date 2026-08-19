# Reinforcement Learning Module
# Custom AlphaZero-style setup for physics hypothesis generation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
import os
import json
import time
from abc import ABC, abstractmethod

# Try to import optional dependencies
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Reinforcement learning features will be limited.")

class PhysicsEnvironment(ABC):
    """Abstract base class for physics simulation environments"""
    
    @abstractmethod
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state
        
        Returns:
            Initial state observation
        """
        pass
    
    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take a step in the environment with the given action
        
        Args:
            action: Action to take in the environment
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        pass
    
    @abstractmethod
    def render(self) -> None:
        """Render the current state of the environment"""
        pass

class PhysicsHypothesisEnvironment(PhysicsEnvironment):
    """Environment for testing physics hypotheses through simulation"""
    
    def __init__(self, 
                 simulation_type: str = "classical",
                 dimensionality: int = 1,
                 time_steps: int = 100,
                 constraints: Dict[str, Any] = None):
        
        self.simulation_type = simulation_type  # classical, quantum, relativistic, etc.
        self.dimensionality = dimensionality  # 1D, 2D, 3D
        self.time_steps = time_steps
        self.constraints = constraints or {}
        
        # State variables
        self.current_step = 0
        self.current_state = None
        self.history = []
        
        # Initialize the environment
        self._initialize_environment()
        
        print(f"Physics Hypothesis Environment initialized with {simulation_type} simulation.")
    
    def _initialize_environment(self) -> None:
        """Initialize the environment based on simulation type"""
        # Create the initial state based on simulation type and dimensionality
        if self.simulation_type == "classical":
            # For classical mechanics, state might include positions and velocities
            self.state_dim = 2 * self.dimensionality  # position and velocity for each dimension
            self.action_dim = self.dimensionality  # force in each dimension
            
            # Initial state: all zeros
            self.initial_state = np.zeros(self.state_dim)
            
            # Set up physical constants
            self.constants = {
                "mass": 1.0,
                "gravity": 9.8 if "gravity" in self.constraints else 0.0,
                "friction": 0.1 if "friction" in self.constraints else 0.0,
                "dt": 0.01  # time step
            }
            
        elif self.simulation_type == "quantum":
            # For quantum mechanics, state might be a wavefunction
            self.state_dim = 100  # discretized wavefunction
            self.action_dim = 2  # potential parameters
            
            # Initial state: Gaussian wavepacket
            x = np.linspace(-5, 5, self.state_dim)
            self.initial_state = np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
            
            # Set up physical constants
            self.constants = {
                "hbar": 1.0,  # reduced Planck constant
                "mass": 1.0,
                "dt": 0.01  # time step
            }
            
        elif self.simulation_type == "relativistic":
            # For relativistic mechanics
            self.state_dim = 4 * self.dimensionality  # 4-position and 4-momentum
            self.action_dim = self.dimensionality  # 4-force
            
            # Initial state: rest
            self.initial_state = np.zeros(self.state_dim)
            self.initial_state[0] = 1.0  # rest mass energy
            
            # Set up physical constants
            self.constants = {
                "c": 1.0,  # speed of light
                "mass": 1.0,
                "dt": 0.01  # time step
            }
            
        else:
            # Default to simple harmonic oscillator
            self.state_dim = 2  # position and velocity
            self.action_dim = 1  # force
            
            # Initial state: displaced from equilibrium
            self.initial_state = np.array([1.0, 0.0])
            
            # Set up physical constants
            self.constants = {
                "mass": 1.0,
                "spring_constant": 1.0,
                "dt": 0.01  # time step
            }
        
        # Reset to initial state
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state
        
        Returns:
            Initial state observation
        """
        self.current_step = 0
        self.current_state = self.initial_state.copy()
        self.history = [self.current_state.copy()]
        
        return self.current_state
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take a step in the environment with the given action
        
        Args:
            action: Action to take (forces/potentials to apply)
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        # Ensure action has correct shape
        action = np.array(action).flatten()[:self.action_dim]
        if action.shape[0] < self.action_dim:
            action = np.pad(action, (0, self.action_dim - action.shape[0]))
        
        # Update state based on simulation type
        if self.simulation_type == "classical":
            self._classical_step(action)
        elif self.simulation_type == "quantum":
            self._quantum_step(action)
        elif self.simulation_type == "relativistic":
            self._relativistic_step(action)
        else:
            self._harmonic_oscillator_step(action)
        
        # Increment step counter
        self.current_step += 1
        
        # Store state in history
        self.history.append(self.current_state.copy())
        
        # Calculate reward based on physical plausibility
        reward = self._calculate_reward()
        
        # Check if episode is done
        done = self.current_step >= self.time_steps
        
        # Additional info
        info = {
            "step": self.current_step,
            "physical_plausibility": reward,
            "energy": self._calculate_energy()
        }
        
        return self.current_state, reward, done, info
    
    def _classical_step(self, action: np.ndarray) -> None:
        """Update state using classical mechanics"""
        # Extract current position and velocity
        pos = self.current_state[:self.dimensionality]
        vel = self.current_state[self.dimensionality:]
        
        # Constants
        m = self.constants["mass"]
        g = self.constants["gravity"]
        f = self.constants["friction"]
        dt = self.constants["dt"]
        
        # Calculate acceleration (F = ma)
        # Include gravity and friction if applicable
        acc = action / m
        if g > 0 and self.dimensionality >= 2:
            acc[-1] -= g  # Apply gravity in the last dimension (e.g., y or z)
        
        if f > 0:
            acc -= f * vel  # Apply friction proportional to velocity
        
        # Update velocity: v = v + a*dt
        vel_new = vel + acc * dt
        
        # Update position: x = x + v*dt + 0.5*a*dt^2
        pos_new = pos + vel * dt + 0.5 * acc * dt**2
        
        # Update state
        self.current_state[:self.dimensionality] = pos_new
        self.current_state[self.dimensionality:] = vel_new
    
    def _quantum_step(self, action: np.ndarray) -> None:
        """Update state using quantum mechanics (simplified)"""
        # This is a very simplified quantum simulation
        # In a real implementation, you would solve the Schrödinger equation
        
        # Constants
        hbar = self.constants["hbar"]
        m = self.constants["mass"]
        dt = self.constants["dt"]
        
        # Create spatial grid
        x = np.linspace(-5, 5, self.state_dim)
        dx = x[1] - x[0]
        
        # Current wavefunction
        psi = self.current_state
        
        # Create potential from action
        V = action[0] * x**2 + action[1] * x  # Quadratic + linear potential
        
        # Kinetic energy operator (second derivative) using finite differences
        # d²ψ/dx² ≈ (ψ(x+dx) - 2ψ(x) + ψ(x-dx)) / dx²
        d2psi = np.zeros_like(psi)
        d2psi[1:-1] = (psi[2:] - 2*psi[1:-1] + psi[:-2]) / dx**2
        
        # Time evolution using Euler method (not stable for real quantum sims)
        # dψ/dt = -i/ħ * ((-ħ²/2m) * d²ψ/dx² + V*ψ)
        dpsi_dt = -1j / hbar * ((-hbar**2 / (2*m)) * d2psi + V * psi)
        psi_new = psi + dpsi_dt * dt
        
        # Normalize the wavefunction
        psi_new = psi_new / np.sqrt(np.sum(np.abs(psi_new)**2) * dx)
        
        # Update state
        self.current_state = psi_new.real  # Simplified: just keep real part
    
    def _relativistic_step(self, action: np.ndarray) -> None:
        """Update state using relativistic mechanics (simplified)"""
        # This is a simplified relativistic simulation
        
        # Constants
        c = self.constants["c"]  # speed of light
        m = self.constants["mass"]  # rest mass
        dt = self.constants["dt"]
        
        # Extract 4-position and 4-momentum
        # For simplicity, we'll just use 3+1 coordinates
        t = self.current_step * dt
        x = self.current_state[:self.dimensionality]  # spatial position
        p = self.current_state[self.dimensionality:2*self.dimensionality]  # spatial momentum
        E = self.current_state[2*self.dimensionality]  # energy
        
        # Calculate gamma factor
        p_squared = np.sum(p**2)
        gamma = E / (m * c**2)
        
        # Update momentum with relativistic force
        p_new = p + action * dt
        
        # Recalculate energy: E² = (pc)² + (mc²)²
        p_squared_new = np.sum(p_new**2)
        E_new = np.sqrt((p_squared_new * c**2) + (m * c**2)**2)
        
        # Update position: dx/dt = p/(mγ)
        gamma_new = E_new / (m * c**2)
        x_new = x + (p_new / (m * gamma_new)) * dt
        
        # Update state
        self.current_state[:self.dimensionality] = x_new
        self.current_state[self.dimensionality:2*self.dimensionality] = p_new
        self.current_state[2*self.dimensionality] = E_new
    
    def _harmonic_oscillator_step(self, action: np.ndarray) -> None:
        """Update state for a simple harmonic oscillator"""
        # Extract position and velocity
        x = self.current_state[0]
        v = self.current_state[1]
        
        # Constants
        m = self.constants["mass"]
        k = self.constants["spring_constant"]
        dt = self.constants["dt"]
        
        # Calculate acceleration: a = (F - kx) / m
        a = (action[0] - k * x) / m
        
        # Update velocity and position
        v_new = v + a * dt
        x_new = x + v_new * dt
        
        # Update state
        self.current_state[0] = x_new
        self.current_state[1] = v_new
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on physical plausibility
        
        Returns:
            Reward value (higher is better)
        """
        # Base reward
        reward = 0.0
        
        # Check conservation laws
        energy_conservation = self._check_energy_conservation()
        momentum_conservation = self._check_momentum_conservation()
        
        # Reward for conserving energy and momentum
        reward += 5.0 * energy_conservation
        reward += 3.0 * momentum_conservation
        
        # Penalize extreme values
        if np.any(np.abs(self.current_state) > 1e3):
            reward -= 10.0
        
        # Additional physics-based rewards could be added here
        # For example, matching known solutions or experimental data
        
        return reward
    
    def _check_energy_conservation(self) -> float:
        """Check how well energy is conserved
        
        Returns:
            Score between 0 and 1 (1 = perfect conservation)
        """
        if len(self.history) < 2:
            return 1.0
        
        # Calculate energy for current and previous state
        current_energy = self._calculate_energy()
        previous_energy = self._calculate_energy(self.history[-2])
        
        # Calculate relative change
        if abs(previous_energy) < 1e-10:
            return 1.0 if abs(current_energy) < 1e-10 else 0.0
        
        relative_change = abs(current_energy - previous_energy) / abs(previous_energy)
        
        # Convert to score (1 = no change, 0 = large change)
        return np.exp(-10 * relative_change)
    
    def _check_momentum_conservation(self) -> float:
        """Check how well momentum is conserved
        
        Returns:
            Score between 0 and 1 (1 = perfect conservation)
        """
        if len(self.history) < 2 or self.simulation_type not in ["classical", "relativistic"]:
            return 1.0
        
        # Extract momentum from current and previous state
        if self.simulation_type == "classical":
            current_momentum = self.constants["mass"] * self.current_state[self.dimensionality:2*self.dimensionality]
            previous_momentum = self.constants["mass"] * self.history[-2][self.dimensionality:2*self.dimensionality]
        else:  # relativistic
            current_momentum = self.current_state[self.dimensionality:2*self.dimensionality]
            previous_momentum = self.history[-2][self.dimensionality:2*self.dimensionality]
        
        # Calculate magnitude of change
        momentum_change = np.linalg.norm(current_momentum - previous_momentum)
        previous_magnitude = np.linalg.norm(previous_momentum)
        
        # Convert to score
        if previous_magnitude < 1e-10:
            return 1.0 if momentum_change < 1e-10 else 0.0
        
        relative_change = momentum_change / previous_magnitude
        return np.exp(-10 * relative_change)
    
    def _calculate_energy(self, state: np.ndarray = None) -> float:
        """Calculate the total energy of the system
        
        Args:
            state: State to calculate energy for (default: current state)
            
        Returns:
            Total energy value
        """
        if state is None:
            state = self.current_state
        
        if self.simulation_type == "classical":
            # Kinetic energy: KE = 0.5 * m * v^2
            vel = state[self.dimensionality:]
            kinetic = 0.5 * self.constants["mass"] * np.sum(vel**2)
            
            # Potential energy: PE = mgh (if gravity is enabled)
            potential = 0.0
            if self.constants["gravity"] > 0 and self.dimensionality >= 2:
                height = state[self.dimensionality-1]  # y or z coordinate
                potential = self.constants["mass"] * self.constants["gravity"] * height
            
            return kinetic + potential
            
        elif self.simulation_type == "harmonic_oscillator":
            # Kinetic energy: KE = 0.5 * m * v^2
            kinetic = 0.5 * self.constants["mass"] * state[1]**2
            
            # Potential energy: PE = 0.5 * k * x^2
            potential = 0.5 * self.constants["spring_constant"] * state[0]**2
            
            return kinetic + potential
            
        elif self.simulation_type == "relativistic":
            # For relativistic, energy is directly stored in the state
            return state[2*self.dimensionality]
            
        elif self.simulation_type == "quantum":
            # For quantum, we would calculate expectation values
            # This is a simplified placeholder
            return 1.0
        
        return 0.0
    
    def render(self, mode: str = "human") -> Optional[plt.Figure]:
        """Render the current state of the environment
        
        Args:
            mode: Rendering mode ('human' or 'rgb_array')
            
        Returns:
            Figure object if mode is 'rgb_array', otherwise None
        """
        fig = plt.figure(figsize=(10, 6))
        
        if self.simulation_type == "classical" or self.simulation_type == "relativistic":
            # Plot trajectory
            if len(self.history) > 1:
                history_array = np.array(self.history)
                
                if self.dimensionality == 1:
                    # 1D: Plot position vs time
                    ax = fig.add_subplot(111)
                    time_steps = np.arange(len(self.history)) * self.constants["dt"]
                    ax.plot(time_steps, history_array[:, 0])
                    ax.set_xlabel('Time')
                    ax.set_ylabel('Position')
                    ax.set_title(f'{self.simulation_type.capitalize()} Simulation: Position vs Time')
                    
                elif self.dimensionality == 2:
                    # 2D: Plot trajectory in x-y plane
                    ax = fig.add_subplot(111)
                    ax.plot(history_array[:, 0], history_array[:, 1])
                    ax.scatter(self.current_state[0], self.current_state[1], 
                              color='red', s=100, label='Current')
                    ax.set_xlabel('X Position')
                    ax.set_ylabel('Y Position')
                    ax.set_title(f'{self.simulation_type.capitalize()} Simulation: 2D Trajectory')
                    ax.legend()
                    
                elif self.dimensionality == 3:
                    # 3D: Plot trajectory in x-y-z space
                    ax = fig.add_subplot(111, projection='3d')
                    ax.plot(history_array[:, 0], history_array[:, 1], history_array[:, 2])
                    ax.scatter(self.current_state[0], self.current_state[1], self.current_state[2], 
                              color='red', s=100, label='Current')
                    ax.set_xlabel('X Position')
                    ax.set_ylabel('Y Position')
                    ax.set_zlabel('Z Position')
                    ax.set_title(f'{self.simulation_type.capitalize()} Simulation: 3D Trajectory')
                    ax.legend()
        
        elif self.simulation_type == "quantum":
            # Plot wavefunction
            ax = fig.add_subplot(111)
            x = np.linspace(-5, 5, self.state_dim)
            ax.plot(x, self.current_state)
            ax.set_xlabel('Position')
            ax.set_ylabel('Wavefunction')
            ax.set_title('Quantum Simulation: Wavefunction')
        
        elif self.simulation_type == "harmonic_oscillator":
            # Plot position and phase space
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Position vs time
            time_steps = np.arange(len(self.history)) * self.constants["dt"]
            history_array = np.array(self.history)
            ax1.plot(time_steps, history_array[:, 0])
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Position')
            ax1.set_title('Harmonic Oscillator: Position vs Time')
            
            # Phase space (position vs velocity)
            ax2.plot(history_array[:, 0], history_array[:, 1])
            ax2.scatter(self.current_state[0], self.current_state[1], 
                       color='red', s=100, label='Current')
            ax2.set_xlabel('Position')
            ax2.set_ylabel('Velocity')
            ax2.set_title('Harmonic Oscillator: Phase Space')
            ax2.legend()
        
        plt.tight_layout()
        
        if mode == "human":
            plt.show()
            return None
        else:  # 'rgb_array'
            return fig

class PhysicsRLAgent:
    """Reinforcement learning agent for physics hypothesis generation"""
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 128,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.1,
                 epsilon_decay: float = 0.995):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma  # discount factor
        
        # Exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Experience replay buffer
        self.buffer_size = 10000
        self.batch_size = 64
        self.replay_buffer = []
        
        # Training parameters
        self.update_frequency = 4
        self.step_counter = 0
        
        # Initialize neural network
        self.available = TORCH_AVAILABLE
        if self.available:
            self._initialize_network()
        
        print("Physics RL Agent initialized.")
    
    def _initialize_network(self) -> None:
        """Initialize the neural network for Q-learning"""
        if not self.available:
            print("PyTorch not available. Cannot initialize network.")
            return
        
        # Q-Network for action-value function
        self.q_network = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim)
        )
        
        # Target network for stable learning
        self.target_network = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim)
        )
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # Loss function
        self.loss_fn = nn.MSELoss()
    
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action using epsilon-greedy policy
        
        Args:
            state: Current state observation
            
        Returns:
            Selected action
        """
        if not self.available:
            return np.random.uniform(-1, 1, self.action_dim)
        
        # Epsilon-greedy exploration
        if np.random.random() < self.epsilon:
            # Random action
            return np.random.uniform(-1, 1, self.action_dim)
        else:
            # Greedy action from Q-network
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.q_network(state_tensor)
                action_idx = q_values.argmax().item()
                
                # Convert discrete action index to continuous action
                # This is a simplified mapping - in practice, you would use a more sophisticated approach
                action = np.zeros(self.action_dim)
                action_scale = 2.0 / self.action_dim
                for i in range(self.action_dim):
                    action[i] = -1.0 + (action_idx % self.action_dim) * action_scale
                    action_idx //= self.action_dim
                
                return action
    
    def store_experience(self, state: np.ndarray, action: np.ndarray, 
                        reward: float, next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        if not self.available:
            return
        
        # Add experience to buffer
        self.replay_buffer.append((state, action, reward, next_state, done))
        
        # Limit buffer size
        if len(self.replay_buffer) > self.buffer_size:
            self.replay_buffer.pop(0)
    
    def update(self) -> Dict[str, float]:
        """Update the Q-network using experience replay
        
        Returns:
            Dictionary with training metrics
        """
        if not self.available or len(self.replay_buffer) < self.batch_size:
            return {"loss": 0.0}
        
        # Increment step counter
        self.step_counter += 1
        
        # Only update every update_frequency steps
        if self.step_counter % self.update_frequency != 0:
            return {"loss": 0.0}
        
        # Sample batch from replay buffer
        batch_indices = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in batch_indices]
        
        # Unpack batch
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        
        # Compute current Q values
        current_q = self.q_network(states)
        
        # Compute target Q values
        with torch.no_grad():
            target_q = rewards + self.gamma * (1 - dones) * self.target_network(next_states).max(1)[0]
        
        # Compute loss
        loss = self.loss_fn(current_q.mean(), target_q.mean())
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network occasionally
        if self.step_counter % (self.update_frequency * 10) == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return {"loss": loss.item()}
    
    def train(self, env: PhysicsEnvironment, episodes: int = 100, 
             max_steps: int = 1000, render_every: int = 10) -> Dict[str, List[float]]:
        """Train the agent in the environment
        
        Args:
            env: Physics environment to train in
            episodes: Number of episodes to train for
            max_steps: Maximum steps per episode
            render_every: Render environment every this many episodes
            
        Returns:
            Dictionary with training metrics
        """
        if not self.available:
            return {"rewards": [], "losses": []}
        
        rewards_history = []
        losses_history = []
        best_reward = float('-inf')
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            episode_losses = []
            
            for step in range(max_steps):
                # Select and take action
                action = self.select_action(state)
                next_state, reward, done, info = env.step(action)
                
                # Store experience
                self.store_experience(state, action, reward, next_state, done)
                
                # Update agent
                update_info = self.update()
                if "loss" in update_info and update_info["loss"] > 0:
                    episode_losses.append(update_info["loss"])
                
                # Update state and accumulate reward
                state = next_state
                episode_reward += reward
                
                # Render if needed
                if episode % render_every == 0 and step == max_steps - 1:
                    env.render()
                
                if done:
                    break
            
            # Record metrics
            rewards_history.append(episode_reward)
            if episode_losses:
                losses_history.append(np.mean(episode_losses))
            else:
                losses_history.append(0.0)
            
            # Track best performance
            if episode_reward > best_reward:
                best_reward = episode_reward
                self.save_model("best_model.pt")
            
            # Print progress
            if episode % 10 == 0:
                print(f"Episode {episode}/{episodes}, Reward: {episode_reward:.2f}, "
                     f"Epsilon: {self.epsilon:.2f}, Loss: {losses_history[-1]:.6f}")
        
        return {"rewards": rewards_history, "losses": losses_history}
    
    def generate_hypothesis(self, env: PhysicsEnvironment, 
                          n_steps: int = 100) -> Dict[str, Any]:
        """Generate a physics hypothesis by running the trained agent
        
        Args:
            env: Physics environment to test in
            n_steps: Number of steps to run
            
        Returns:
            Dictionary with hypothesis details
        """
        if not self.available:
            return {"status": "error", "message": "PyTorch not available"}
        
        # Set agent to evaluation mode
        self.epsilon = 0.0  # No exploration
        
        # Run the agent
        state = env.reset()
        actions = []
        states = [state.copy()]
        rewards = []
        energies = []
        
        for step in range(n_steps):
            # Select action
            action = self.select_action(state)
            actions.append(action.copy())
            
            # Take step
            next_state, reward, done, info = env.step(action)
            
            # Record data
            states.append(next_state.copy())
            rewards.append(reward)
            energies.append(info["energy"])
            
            # Update state
            state = next_state
            
            if done:
                break
        
        # Analyze the trajectory to extract physical laws
        hypothesis = self._extract_physical_laws(states, actions, rewards, energies, env)
        
        return hypothesis
    
    def _extract_physical_laws(self, states: List[np.ndarray], actions: List[np.ndarray],
                             rewards: List[float], energies: List[float],
                             env: PhysicsEnvironment) -> Dict[str, Any]:
        """Extract physical laws from the agent's trajectory
        
        Args:
            states: List of states
            actions: List of actions
            rewards: List of rewards
            energies: List of energies
            env: The environment used
            
        Returns:
            Dictionary with extracted physical laws
        """
        # Convert to numpy arrays for analysis
        states_array = np.array(states)
        actions_array = np.array(actions)
        
        # Basic hypothesis structure
        hypothesis = {
            "simulation_type": env.simulation_type,
            "dimensionality": env.dimensionality,
            "constants": {},
            "equations": {},
            "conservation_laws": {},
            "plausibility_score": np.mean(rewards),
            "energy_conservation": self._analyze_conservation(energies)
        }
        
        # Extract constants based on simulation type
        if env.simulation_type == "classical":
            # Try to extract mass from F=ma relationship
            # a = F/m, so m = F/a
            if env.dimensionality == 1:
                # Extract position and velocity
                positions = states_array[:, 0]
                velocities = states_array[:, 1]
                
                # Calculate accelerations: a = dv/dt
                accelerations = np.diff(velocities) / env.constants["dt"]
                
                # Forces are the actions
                forces = actions_array[:-1, 0]  # Match length with accelerations
                
                # Estimate mass: m = F/a (avoid division by zero)
                valid_indices = np.abs(accelerations) > 1e-6
                if np.any(valid_indices):
                    mass_estimates = forces[valid_indices] / accelerations[valid_indices]
                    estimated_mass = np.median(mass_estimates)  # Use median for robustness
                    hypothesis["constants"]["mass"] = float(estimated_mass)
                    
                    # Check if this matches a known equation (F = ma)
                    hypothesis["equations"]["motion"] = "F = m * a"
                
                # Check for harmonic motion (F = -kx)
                if np.corrcoef(positions[:-1], -forces)[0, 1] > 0.7:  # Strong correlation
                    # Estimate spring constant: k = -F/x
                    valid_indices = np.abs(positions[:-1]) > 1e-6
                    if np.any(valid_indices):
                        k_estimates = -forces[valid_indices] / positions[:-1][valid_indices]
                        estimated_k = np.median(k_estimates)
                        hypothesis["constants"]["spring_constant"] = float(estimated_k)
                        hypothesis["equations"]["force"] = "F = -k * x"
        
        elif env.simulation_type == "quantum":
            # For quantum systems, we might identify potential shape
            hypothesis["equations"]["wavefunction"] = "Schrödinger equation: iħ∂ψ/∂t = -ħ²/2m ∂²ψ/∂x² + V(x)ψ"
            
            # Try to identify potential shape from actions
            if np.mean(np.abs(actions_array[:, 0])) > np.mean(np.abs(actions_array[:, 1])):
                hypothesis["equations"]["potential"] = "V(x) = ax²"
            else:
                hypothesis["equations"]["potential"] = "V(x) = bx"
        
        elif env.simulation_type == "relativistic":
            # For relativistic systems
            hypothesis["equations"]["energy"] = "E² = (pc)² + (mc²)²"
            hypothesis["equations"]["momentum"] = "p = mγv"
            hypothesis["constants"]["speed_of_light"] = env.constants["c"]
        
        return hypothesis
    
    def _analyze_conservation(self, values: List[float]) -> Dict[str, float]:
        """Analyze how well a quantity is conserved
        
        Args:
            values: List of values to analyze
            
        Returns:
            Dictionary with conservation metrics
        """
        if not values:
            return {"conserved": False, "variation": 1.0}
        
        # Calculate statistics
        mean_value = np.mean(values)
        std_value = np.std(values)
        
        # Relative variation
        if abs(mean_value) < 1e-10:
            relative_variation = 0.0 if std_value < 1e-10 else 1.0
        else:
            relative_variation = std_value / abs(mean_value)
        
        # Consider conserved if variation is small
        is_conserved = relative_variation < 0.05
        
        return {
            "conserved": is_conserved,
            "variation": float(relative_variation),
            "mean": float(mean_value),
            "std": float(std_value)
        }
    
    def save_model(self, filepath: str) -> Dict[str, Any]:
        """Save the trained model
        
        Args:
            filepath: Path to save the model
            
        Returns:
            Dictionary with save status
        """
        if not self.available:
            return {"status": "error", "message": "PyTorch not available"}
        
        try:
            # Save model state
            torch.save({
                "q_network_state": self.q_network.state_dict(),
                "target_network_state": self.target_network.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim
            }, filepath)
            
            return {"status": "success", "message": f"Model saved to {filepath}"}
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @classmethod
    def load_model(cls, filepath: str) -> 'PhysicsRLAgent':
        """Load a previously trained model
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded PhysicsRLAgent instance
        """
        if not TORCH_AVAILABLE:
            print("PyTorch not available. Cannot load model.")
            return cls(1, 1)
        
        try:
            # Load model state
            checkpoint = torch.load(filepath)
            
            # Create new agent with saved parameters
            agent = cls(
                state_dim=checkpoint["state_dim"],
                action_dim=checkpoint["action_dim"],
                hidden_dim=checkpoint["hidden_dim"]
            )
            
            # Load network states
            agent.q_network.load_state_dict(checkpoint["q_network_state"])
            agent.target_network.load_state_dict(checkpoint["target_network_state"])
            agent.optimizer.load_state_dict(checkpoint["optimizer_state"])
            agent.epsilon = checkpoint["epsilon"]
            
            return agent
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return cls(1, 1)