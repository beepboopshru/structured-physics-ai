import numpy as np
import random
import time
from typing import Dict, List, Any, Optional
from physics_simulation import PhysicsSimulation, PhysicalObject, GravitationalForce, ElectricForce
from hypothesis_generator import HypothesisGenerator, Hypothesis
from metacognition import MetaCognition

class PhysAIcs:
    """Main system integrating physics simulation, hypothesis generation, and metacognition"""
    def __init__(self):
        self.simulation = PhysicsSimulation()
        self.hypothesis_generator = HypothesisGenerator()
        self.metacognition = MetaCognition()
        self.hypotheses = []
        self.discoveries = []
        self.fuel = 100.0  # Resource for experiments
        self.max_hypotheses = 10  # Maximum number of hypotheses to generate
        self.max_discoveries = 5  # Maximum number of discoveries to store

    def generate_hypothesis(self) -> Dict[str, Any]:
        """Generate a new physics hypothesis"""
        if len(self.hypotheses) < self.max_hypotheses:
            # Generate hypothesis
            hypothesis = self.hypothesis_generator.generate()
            self.hypotheses.append(hypothesis)

            # Consume fuel
            self.fuel -= 5.0

            return {
                "hypothesis": hypothesis.name,
                "formula": hypothesis.formula,
                "parameters": hypothesis.parameters,
                "fuel_remaining": self.fuel
            }
        else:
            return {"error": "Maximum number of hypotheses reached"}

    def setup_basic_simulation(self) -> PhysicsSimulation:
        """Set up a basic physics simulation for testing hypotheses"""
        # Create a new simulation
        simulation = PhysicsSimulation()
        
        # Create some basic objects for testing
        # A central massive object (like a star)
        central_object = PhysicalObject(
            mass=1.0e30,  # kg
            position=np.array([0.0, 0.0, 0.0]),  # m
            name="Central Object"
        )
        
        # An orbiting object (like a planet)
        orbiting_object = PhysicalObject(
            mass=1.0e24,  # kg
            position=np.array([1.0e11, 0.0, 0.0]),  # m
            velocity=np.array([0.0, 3.0e4, 0.0]),  # m/s
            name="Orbiting Object"
        )
        
        # A smaller orbiting object (like a moon)
        small_object = PhysicalObject(
            mass=1.0e22,  # kg
            position=np.array([1.1e11, 0.0, 0.0]),  # m
            velocity=np.array([0.0, 3.5e4, 0.0]),  # m/s
            name="Small Object"
        )
        
        # Add objects to simulation
        simulation.add_object(central_object)
        simulation.add_object(orbiting_object)
        simulation.add_object(small_object)
        
        # Add gravitational force between all objects
        gravity = GravitationalForce()
        simulation.add_force(gravity, [central_object, orbiting_object, small_object], 
                           [central_object, orbiting_object, small_object])
        
        # Run the simulation for a period of time
        simulation.run(duration=1.0e7, dt=1.0e5)  # Run for about 3 months with large time steps
        
        return simulation
        
    def test_hypothesis(self, index: int) -> Dict[str, Any]:
        """Test a hypothesis"""
        if index < 0 or index >= len(self.hypotheses):
            return {"error": "Invalid hypothesis index"}

        hypothesis = self.hypotheses[index]

        # Set up a simulation for testing
        test_simulation = self.setup_basic_simulation()

        # Test the hypothesis
        result = hypothesis.test(test_simulation)

        # Metacognitive evaluation
        meta_eval = self.metacognition.evaluate_hypothesis(hypothesis)

        # Consume fuel
        self.fuel -= 10.0

        # Check if this is a discovery
        is_discovery = result["accuracy"] > 0.8
        if is_discovery and hypothesis.name not in [d["name"] for d in self.discoveries]:
            if len(self.discoveries) < self.max_discoveries:
                self.discoveries.append({
                    "name": hypothesis.name,
                    "formula": hypothesis.formula,
                    "accuracy": result["accuracy"],
                    "time": time.time()
                })
                # Reward for discovery
                fuel_reward = 20.0
                self.fuel += fuel_reward
                return {
                    "result": "success",
                    "accuracy": result["accuracy"],
                    "meta_evaluation": meta_eval,
                    "law": hypothesis.name,
                    "fuel_reward": fuel_reward,
                    "fuel_remaining": self.fuel
                }
            else:
                return {"error": "Maximum number of discoveries reached"}
        else:
            return {
                "result": "completed",
                "accuracy": result["accuracy"],
                "meta_evaluation": meta_eval,
                "fuel_remaining": self.fuel
            }

    def conduct_experiment(self) -> Dict[str, Any]:
        """Conduct an experiment to gather data"""
        # Choose a hypothesis to focus on
        hypothesis = random.choice(self.hypotheses) if self.hypotheses else self.generate_hypothesis()["hypothesis"]

        # Get experiment suggestion from metacognition
        experiment = self.metacognition.suggest_experiment(hypothesis)

        # Consume fuel
        self.fuel -= experiment["parameters"]["complexity"]

        # Simulate experiment outcome
        outcome = {
            "data_quality": random.uniform(0.5, 0.9),
            "insights": ["correlation between variables", "unexpected behavior at boundary"],
            "new_questions": ["What happens if we change parameter X?", "Is there a threshold effect?"]
        }

        # Update metacognition
        self.metacognition.curiosity = min(1.0, self.metacognition.curiosity + 0.1)

        return {
            "type": experiment["type"],
            "hypothesis": hypothesis.name,
            "outcome": outcome,
            "fuel_remaining": self.fuel
        }

    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the system"""
        return {
            "fuel": self.fuel,
            "hypotheses": len(self.hypotheses),
            "discoveries": len(self.discoveries),
            "metacognition": {
                "self_awareness": self.metacognition.self_awareness,
                "confidence": self.metacognition.confidence,
                "curiosity": self.metacognition.curiosity
            }
        }