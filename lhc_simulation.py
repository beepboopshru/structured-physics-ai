from physics_simulation import PhysicsSimulation, PhysicalObject
from advanced_forces import ElectromagneticForce
import numpy as np

class LHCSimulation:
    def __init__(self):
        self.simulation = PhysicsSimulation()
        self.detectors = []

    def create_proton_beam(self, num_protons, energy):
        """Create a proton beam with specified energy"""
        protons = []
        for i in range(num_protons):
            proton = PhysicalObject(
                mass=938.27208816,  # MeV/c^2
                charge=1.0,  # in units of e
                position=np.array([0.0, 0.0, 0.0]),
                velocity=np.array([0.0, 0.0, energy/938.27208816]),
                name=f"Proton {i+1}"
            )
            protons.append(proton)
        return protons

    def setup_collision(self, beam1, beam2):
        """Set up collision between two proton beams"""
        for proton in beam1:
            self.simulation.add_object(proton)
        for proton in beam2:
            self.simulation.add_object(proton)

        # Add electromagnetic force
        em_force = ElectromagneticForce()
        self.simulation.add_force(em_force, beam1 + beam2, beam1 + beam2)

    def add_detector(self, detector_type):
        """Add a detector system to track particle collisions"""
        self.detectors.append(detector_type)

    def run_simulation(self, duration, dt):
        """Run the LHC simulation"""
        self.simulation.run(duration=duration, dt=dt)

    def get_collision_data(self):
        """Retrieve collision data from detectors"""
        data = {}
        for detector in self.detectors:
            data.update(detector.get_data())
        return data