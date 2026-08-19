import numpy as np
import time
from typing import Dict, List, Any, Tuple, Optional

class PhysicalObject:
    """Represents a physical object in the simulation"""
    def __init__(self, position: np.ndarray, mass: float = 1.0, velocity: np.ndarray = None, 
                 acceleration: np.ndarray = None, name: str = "Object", charge: float = 0.0):
        self.mass = mass
        self.position = position
        self.velocity = velocity if velocity is not None else np.zeros_like(position)
        self.acceleration = acceleration if acceleration is not None else np.zeros_like(position)
        self.name = name
        self.charge = charge  # Added charge attribute for electrical simulations
        self.forces = []
        
        # History for tracking
        self.position_history = []
        self.velocity_history = []
        self.acceleration_history = []
        self.energy_history = []
        
    def update(self, dt: float):
        """Update position and velocity based on current acceleration"""
        # Update velocity using current acceleration
        self.velocity += self.acceleration * dt
        
        # Update position using updated velocity
        self.position += self.velocity * dt
        
        # Record history
        self.position_history.append(self.position.copy())
        self.velocity_history.append(self.velocity.copy())
        self.acceleration_history.append(self.acceleration.copy())
        
        # Calculate and record energy
        kinetic_energy = 0.5 * self.mass * np.sum(self.velocity**2)
        self.energy_history.append(kinetic_energy)
        
    def apply_force(self, force: np.ndarray):
        """Apply a force to the object"""
        self.forces.append(force)
        
    def reset_forces(self):
        """Reset all forces acting on the object"""
        self.forces = []
        
    def calculate_acceleration(self):
        """Calculate acceleration based on all forces"""
        total_force = np.sum(self.forces, axis=0) if self.forces else np.zeros_like(self.position)
        self.acceleration = total_force / self.mass
        return self.acceleration

class Force:
    """Base class for physical forces"""
    def __init__(self, name: str = "Generic Force"):
        self.name = name
        
    def calculate(self, obj1: PhysicalObject, obj2: PhysicalObject = None) -> np.ndarray:
        """Calculate the force between two objects"""
        return np.zeros_like(obj1.position)

class GravitationalForce(Force):
    """Gravitational force between objects"""
    def __init__(self, G: float = 6.67430e-11):
        super().__init__("Gravitational Force")
        self.G = G  # Gravitational constant
        
    def calculate(self, obj1: PhysicalObject, obj2: PhysicalObject) -> np.ndarray:
        """Calculate the gravitational force between two objects"""
        # Vector from obj1 to obj2
        r_vec = obj2.position - obj1.position
        
        # Distance between objects
        r = np.linalg.norm(r_vec)
        
        # Avoid division by zero
        if r < 1e-10:
            return np.zeros_like(obj1.position)
        
        # Gravitational force magnitude
        force_mag = self.G * obj1.mass * obj2.mass / (r**2)
        
        # Direction of force (unit vector)
        force_dir = r_vec / r
        
        # Force vector
        force = force_mag * force_dir
        
        return force

class ElectricForce(Force):
    """Electric force between charged objects"""
    def __init__(self, k: float = 8.9875e9):
        super().__init__("Electric Force")
        self.k = k  # Coulomb constant
        
    def calculate(self, obj1: PhysicalObject, obj2: PhysicalObject) -> np.ndarray:
        """Calculate the electric force between two charged objects"""
        # This is a simplified implementation
        # In a real simulation, objects would have a charge property
        if not hasattr(obj1, 'charge') or not hasattr(obj2, 'charge'):
            return np.zeros_like(obj1.position)
            
        # Vector from obj1 to obj2
        r_vec = obj2.position - obj1.position
        
        # Distance between objects
        r = np.linalg.norm(r_vec)
        
        # Avoid division by zero
        if r < 1e-10:
            return np.zeros_like(obj1.position)
        
        # Electric force magnitude
        force_mag = self.k * obj1.charge * obj2.charge / (r**2)
        
        # Direction of force (unit vector)
        force_dir = r_vec / r
        
        # Force vector
        force = force_mag * force_dir
        
        return force

class PhysicsSimulation:
    """Simulation environment for physical systems"""
    def __init__(self):
        self.objects = []
        self.forces = []
        self.time = 0.0
        self.data = {}
        
    def add_object(self, obj: PhysicalObject):
        """Add an object to the simulation"""
        self.objects.append(obj)
        
    def add_force(self, force: Force, source_objects: List[PhysicalObject], 
                 target_objects: List[PhysicalObject]):
        """Add a force interaction between objects"""
        self.forces.append({
            'force': force,
            'sources': source_objects,
            'targets': target_objects
        })
        
    def step(self, dt: float):
        """Advance the simulation by one time step"""
        # Reset forces on all objects
        for obj in self.objects:
            obj.reset_forces()
        
        # Calculate and apply all forces
        for force_info in self.forces:
            force = force_info['force']
            sources = force_info['sources']
            targets = force_info['targets']
            
            for source in sources:
                for target in targets:
                    if source != target:  # Avoid self-interaction
                        # Calculate force from source to target
                        force_vec = force.calculate(source, target)
                        
                        # Apply force to target (action)
                        target.apply_force(force_vec)
                        
                        # Apply equal and opposite force to source (reaction)
                        source.apply_force(-force_vec)
        
        # Calculate new accelerations based on forces
        for obj in self.objects:
            obj.calculate_acceleration()
        
        # Update positions and velocities
        for obj in self.objects:
            obj.update(dt)
        
        # Update simulation time
        self.time += dt
        
    def run(self, duration: float, dt: float):
        """Run the simulation for a specified duration"""
        steps = int(duration / dt)
        
        # Initialize history arrays for each object
        for obj in self.objects:
            obj.position_history = [obj.position.copy()]
            obj.velocity_history = [obj.velocity.copy()]
            obj.acceleration_history = [obj.acceleration.copy()]
            obj.energy_history = [0.5 * obj.mass * np.sum(obj.velocity**2)]
        
        # Run simulation steps
        for _ in range(steps):
            self.step(dt)
            
        # Convert history lists to numpy arrays for easier analysis
        for obj in self.objects:
            obj.position_history = np.array(obj.position_history)
            obj.velocity_history = np.array(obj.velocity_history)
            obj.acceleration_history = np.array(obj.acceleration_history)
            obj.energy_history = np.array(obj.energy_history)
            
    def get_data(self) -> Dict[str, Any]:
        """Get simulation data for analysis and visualization"""
        data = {}
        
        for obj in self.objects:
            data[obj.name] = {
                'mass': obj.mass,
                'position_history': obj.position_history,
                'velocity_history': obj.velocity_history,
                'acceleration_history': obj.acceleration_history,
                'energy_history': obj.energy_history
            }
            
        return data
    
    def reset(self):
        """Reset the simulation to its initial state"""
        self.objects = []
        self.forces = []
        self.time = 0.0
        self.data = {}