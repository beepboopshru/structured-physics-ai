# PhysAIcs - Visualization Module

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Dict, List, Any, Optional
import time

class PhysicsVisualizer:
    """Visualization tools for physics simulations and hypothesis testing"""
    
    def __init__(self, figsize=(10, 8)):
        self.figsize = figsize
        self.current_figure = None
        self.current_axes = None
    
    def plot_trajectory(self, data: Dict[str, Any], objects: Optional[List[str]] = None, 
                       dimensions: List[int] = [0, 1], title: str = "Object Trajectories"):
        """Plot the trajectories of objects in the simulation"""
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # If no objects specified, plot all
        if objects is None:
            objects = list(data.keys())
        
        # Plot each object's trajectory
        for obj_name in objects:
            if obj_name in data:
                obj_data = data[obj_name]
                positions = obj_data["position_history"]
                
                # Extract the specified dimensions
                if len(dimensions) == 2 and positions.shape[1] >= max(dimensions) + 1:
                    x_dim, y_dim = dimensions
                    x = positions[:, x_dim]
                    y = positions[:, y_dim]
                    
                    # Plot trajectory
                    ax.plot(x, y, label=obj_name)
                    
                    # Mark start and end positions
                    ax.scatter(x[0], y[0], marker='o', color='green', s=50, label=f"{obj_name} Start")
                    ax.scatter(x[-1], y[-1], marker='x', color='red', s=50, label=f"{obj_name} End")
        
        # Set labels and title
        ax.set_xlabel(f"Position Dimension {dimensions[0]}")
        ax.set_ylabel(f"Position Dimension {dimensions[1]}")
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        # Equal aspect ratio for spatial dimensions
        ax.set_aspect('equal', 'datalim')
        
        # Store current figure and axes
        self.current_figure = fig
        self.current_axes = ax
        
        return fig, ax
    
    def animate_simulation(self, data: Dict[str, Any], objects: Optional[List[str]] = None,
                          dimensions: List[int] = [0, 1], interval: int = 50,
                          title: str = "Physics Simulation", save_path: Optional[str] = None):
        """Create an animation of the simulation"""
        # If no objects specified, animate all
        if objects is None:
            objects = list(data.keys())
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Set up plot elements
        plots = {}
        max_frames = 0
        
        # Initialize plots and determine max frames
        for obj_name in objects:
            if obj_name in data:
                obj_data = data[obj_name]
                positions = obj_data["position_history"]
                max_frames = max(max_frames, len(positions))
                
                # Extract the specified dimensions
                if len(dimensions) == 2 and positions.shape[1] >= max(dimensions) + 1:
                    x_dim, y_dim = dimensions
                    
                    # Create empty line
                    line, = ax.plot([], [], 'o-', label=obj_name, markersize=8)
                    plots[obj_name] = {
                        "line": line,
                        "positions": positions,
                        "x_dim": x_dim,
                        "y_dim": y_dim
                    }
        
        # Set labels and title
        ax.set_xlabel(f"Position Dimension {dimensions[0]}")
        ax.set_ylabel(f"Position Dimension {dimensions[1]}")
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        # Find axis limits
        x_min, x_max, y_min, y_max = float('inf'), float('-inf'), float('inf'), float('-inf')
        
        for obj_info in plots.values():
            positions = obj_info["positions"]
            x_dim, y_dim = obj_info["x_dim"], obj_info["y_dim"]
            
            x = positions[:, x_dim]
            y = positions[:, y_dim]
            
            x_min = min(x_min, np.min(x))
            x_max = max(x_max, np.max(x))
            y_min = min(y_min, np.min(y))
            y_max = max(y_max, np.max(y))
        
        # Add some padding
        padding = max(x_max - x_min, y_max - y_min) * 0.1
        ax.set_xlim(x_min - padding, x_max + padding)
        ax.set_ylim(y_min - padding, y_max + padding)
        
        # Equal aspect ratio for spatial dimensions
        ax.set_aspect('equal', 'datalim')
        
        # Time display
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)
        
        # Initialization function
        def init():
            for obj_info in plots.values():
                obj_info["line"].set_data([], [])
            time_text.set_text('')
            return list(plots.values())[0]["line"], time_text
        
        # Animation function
        def animate(i):
            for obj_name, obj_info in plots.items():
                positions = obj_info["positions"]
                x_dim, y_dim = obj_info["x_dim"], obj_info["y_dim"]
                
                if i < len(positions):
                    # Plot trajectory up to current frame
                    x = positions[:i+1, x_dim]
                    y = positions[:i+1, y_dim]
                    obj_info["line"].set_data(x, y)
            
            # Update time text
            time_text.set_text(f'Time: {i * 0.01:.2f} s')
            
            return list(plots.values())[0]["line"], time_text
        
        # Create animation
        anim = FuncAnimation(fig, animate, frames=max_frames,
                             init_func=init, blit=True, interval=interval)
        
        # Save animation if path provided
        if save_path:
            anim.save(save_path, writer='pillow', fps=30)
        
        # Store current figure and animation
        self.current_figure = fig
        self.current_animation = anim
        
        return anim
    
    def plot_energy(self, data: Dict[str, Any], objects: Optional[List[str]] = None,
                   title: str = "Energy Over Time"):
        """Plot kinetic, potential, and total energy over time"""
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # If no objects specified, plot all
        if objects is None:
            objects = list(data.keys())
        
        # Time values (use the first object's time history)
        if objects and objects[0] in data:
            time_values = np.arange(len(data[objects[0]]["velocity_history"])) * 0.01  # Assuming dt=0.01
            
            # Calculate and plot energy for each object
            for obj_name in objects:
                if obj_name in data:
                    obj_data = data[obj_name]
                    mass = obj_data["mass"]
                    velocities = obj_data["velocity_history"]
                    
                    # Calculate kinetic energy: KE = 0.5 * m * v^2
                    kinetic_energy = 0.5 * mass * np.sum(velocities**2, axis=1)
                    
                    # Plot kinetic energy
                    ax.plot(time_values, kinetic_energy, label=f"{obj_name} Kinetic Energy")
            
            # Set labels and title
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Energy (J)")
            ax.set_title(title)
            ax.legend()
            ax.grid(True)
            
            # Store current figure and axes
            self.current_figure = fig
            self.current_axes = ax
        
        return fig, ax
    
    def plot_hypothesis_accuracy(self, hypothesis_results: List[Dict[str, Any]], 
                               title: str = "Hypothesis Testing Results"):
        """Plot the accuracy of different hypotheses"""
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Extract hypothesis names and accuracies
        names = []
        accuracies = []
        
        for result in hypothesis_results:
            if "name" in result and "accuracy" in result:
                names.append(result["name"])
                accuracies.append(result["accuracy"])
        
        # Create bar chart
        bars = ax.bar(names, accuracies, color='skyblue')
        
        # Add accuracy values on top of bars
        for bar, accuracy in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{accuracy:.2f}', ha='center', va='bottom')
        
        # Set labels and title
        ax.set_xlabel("Hypothesis")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.set_ylim(0, 1.1)  # Assuming accuracy is between 0 and 1
        ax.grid(axis='y')
        
        # Store current figure and axes
        self.current_figure = fig
        self.current_axes = ax
        
        return fig, ax
    
    def plot_metacognition(self, meta_history: List[Dict[str, Any]], 
                         metrics: List[str] = ["self_awareness", "confidence", "curiosity"],
                         title: str = "Metacognitive Metrics Over Time"):
        """Plot the evolution of metacognitive metrics over time"""
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Extract time and metrics
        times = [entry.get("time", i) for i, entry in enumerate(meta_history)]
        
        # Plot each metric
        for metric in metrics:
            values = [entry.get(metric, 0) for entry in meta_history]
            ax.plot(times, values, marker='o', label=metric.replace('_', ' ').title())
        
        # Set labels and title
        ax.set_xlabel("Time")
        ax.set_ylabel("Metric Value")
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        # Store current figure and axes
        self.current_figure = fig
        self.current_axes = ax
        
        return fig, ax
    
    def plot_charge_forces(self, charges: List[Any], title: str = "Electric Charge Interactions"):
        """Plot electric charges and the forces between them"""
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot each charge
        for i, charge in enumerate(charges):
            # Determine color based on charge sign (positive=red, negative=blue)
            color = 'red' if charge.charge > 0 else 'blue'
            size = min(100, max(20, abs(charge.charge) * 1e7))  # Scale size based on charge magnitude
            
            # Plot charge position
            ax.scatter(charge.position[0], charge.position[1], 
                      color=color, s=size, alpha=0.7, 
                      label=f"Charge {i+1}: {charge.charge:.2e} C")
            
            # Plot force vector if available
            if hasattr(charge, 'force'):
                # Scale force vector for visualization
                scale = 1e-9  # Adjust scale factor as needed
                ax.arrow(charge.position[0], charge.position[1], 
                        charge.force[0] * scale, charge.force[1] * scale,
                        head_width=0.1, head_length=0.2, fc=color, ec=color, alpha=0.7)
        
        # Set labels and title
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(title)
        ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1.05))
        ax.grid(True)
        
        # Equal aspect ratio
        ax.set_aspect('equal')
        
        # Store current figure and axes
        self.current_figure = fig
        self.current_axes = ax
        
        return fig, ax
    
    def save_current_figure(self, filepath: str):
        """Save the current figure to a file"""
        if self.current_figure:
            self.current_figure.savefig(filepath, bbox_inches='tight', dpi=300)
            return True
        return False
    
    def show(self):
        """Display all figures"""
        plt.show()

# Example usage
if __name__ == "__main__":
    # Create sample data
    from first import PhysAIcs
    
    # Create PhysAIcs system
    physaics = PhysAIcs()
    
    # Set up a simulation
    simulation = physaics.setup_basic_simulation()
    
    # Run the simulation
    simulation.run(duration=365.25 * 24 * 3600, dt=24 * 3600)  # One Earth year, daily steps
    
    # Get simulation data
    data = simulation.get_data()
    
    # Create visualizer
    visualizer = PhysicsVisualizer()
    
    # Plot trajectories
    visualizer.plot_trajectory(data, title="Earth-Sun System")
    
    # Show plots
    visualizer.show()