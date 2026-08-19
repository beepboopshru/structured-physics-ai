# physics_integration.py
import time
import json
from cognitive_core import CognitiveCore
from meta_cognition import MetaCognition
from physics_discovery import PhysicsDiscoveryModel

class PhysicsDiscoveryCognitiveSystem:
    """
    An integrated system that combines the cognitive core, metacognitive layer,
    and physics discovery model to create an AI that can discover physics laws
    and receive rewards for accurate discoveries.
    """
    def __init__(self):
        self.core = CognitiveCore()
        self.meta = MetaCognition(self.core)
        self.physics_model = PhysicsDiscoveryModel(self.core)
        self.system_history = []
        self.discovery_log = []
    
    def process(self, input_data, context=None):
        """
        Process input data through the cognitive system and physics model.
        """
        # Process through the metacognitive system
        result, meta_state = self.meta.evaluate(input_data, context)
        
        # Check if this is a physics-related query
        physics_related = self._is_physics_related(input_data)
        
        if physics_related:
            # Generate a physics hypothesis if appropriate
            physics_result = self._process_physics_input(input_data)
            result['physics_result'] = physics_result
        
        system_activity = {
            'timestamp': time.time(),
            'input_type': type(input_data).__name__,
            'context': context,
            'result': result,
            'meta_state': meta_state,
            'physics_related': physics_related
        }
        self.system_history.append(system_activity)
        
        return {
            'result': result,
            'meta_state': meta_state,
            'physics_model_status': self.physics_model.get_status() if physics_related else None,
            'system_introspection': self.meta.introspect() if len(self.system_history) % 5 == 0 else None
        }
    
    def _is_physics_related(self, input_data):
        """
        Determine if the input is related to physics.
        """
        if isinstance(input_data, str):
            physics_keywords = ['physics', 'force', 'energy', 'motion', 'gravity', 'momentum', 
                              'acceleration', 'velocity', 'mass', 'experiment', 'hypothesis',
                              'discover', 'law', 'newton', 'einstein', 'quantum', 'relativity']
            
            input_lower = input_data.lower()
            for keyword in physics_keywords:
                if keyword in input_lower:
                    return True
        return False
    
    def _process_physics_input(self, input_data):
        """
        Process physics-related input through the physics discovery model.
        """
        if 'generate hypothesis' in input_data.lower() or 'new hypothesis' in input_data.lower():
            return self.physics_model.generate_hypothesis()
        
        elif 'test hypothesis' in input_data.lower():
            # Extract hypothesis index if provided
            try:
                import re
                index_match = re.search(r'hypothesis\s*(\d+)', input_data)
                if index_match:
                    hypothesis_index = int(index_match.group(1)) - 1  # Convert to 0-indexed
                    return self.physics_model.test_hypothesis(hypothesis_index)
                else:
                    # Test the most recent hypothesis
                    if self.physics_model.hypotheses:
                        return self.physics_model.test_hypothesis(len(self.physics_model.hypotheses) - 1)
                    else:
                        return {"error": "No hypotheses available to test"}
            except Exception as e:
                return {"error": f"Error testing hypothesis: {str(e)}"}
        
        elif 'experiment' in input_data.lower() or 'conduct experiment' in input_data.lower():
            return self.physics_model.conduct_experiment()
        
        elif 'status' in input_data.lower() or 'fuel' in input_data.lower():
            return self.physics_model.get_status()
        
        else:
            # Default to generating a hypothesis
            return self.physics_model.generate_hypothesis()
    
    def simulate_physics_discovery(self, iterations=5):
        """
        Run an automated physics discovery simulation for a specified number of iterations.
        """
        results = []
        
        for i in range(iterations):
            print(f"\nIteration {i+1}/{iterations}:")
            
            # Generate a hypothesis
            hypothesis_result = self.physics_model.generate_hypothesis()
            hypothesis_index = len(self.physics_model.hypotheses) - 1
            
            print(f"Generated hypothesis: {hypothesis_result.get('formula', 'Unknown')}")
            print(f"Accuracy: {hypothesis_result.get('accuracy', 0):.2f}")
            
            # Test the hypothesis
            test_result = self.physics_model.test_hypothesis(hypothesis_index)
            
            print(f"Test result: {test_result.get('result', 'Unknown')}")
            if 'law' in test_result:
                print(f"Discovered: {test_result.get('law')}!")
                print(f"Reward: +{test_result.get('fuel_reward', 0)} fuel")
            
            # Conduct an experiment to gather more data
            experiment_result = self.physics_model.conduct_experiment()
            
            print(f"Conducted experiment: {experiment_result.get('type', 'Unknown')}")
            print(f"Current fuel: {self.physics_model.fuel}")
            
            # Record the iteration results
            iteration_result = {
                'iteration': i+1,
                'hypothesis': hypothesis_result,
                'test_result': test_result,
                'experiment_result': experiment_result,
                'fuel_level': self.physics_model.fuel,
                'discoveries': len(self.physics_model.discovered_laws)
            }
            results.append(iteration_result)
            
            # Break if we run out of fuel
            if self.physics_model.fuel <= 0:
                print("\nOut of fuel! Simulation ended.")
                break
        
        # Summarize the simulation
        print("\n=== Physics Discovery Simulation Summary ===")
        print(f"Total iterations: {len(results)}")
        print(f"Final fuel level: {self.physics_model.fuel}")
        print(f"Laws discovered: {len(self.physics_model.discovered_laws)}")
        for i, law in enumerate(self.physics_model.discovered_laws):
            print(f"  {i+1}. {law['name']}: {law['formula']} (accuracy: {law['accuracy']:.2f})")
        
        return results

# Example usage
if __name__ == "__main__":
    system = PhysicsDiscoveryCognitiveSystem()
    
    # Run a physics discovery simulation
    simulation_results = system.simulate_physics_discovery(iterations=10)
    
    # Save the results to a file
    with open("physics_discovery_results.json", "w") as f:
        json.dump(simulation_results, f, indent=2)
    
    # Interactive mode
    print("\n=== Interactive Mode ===")
    print("Enter your physics queries or type 'exit' to quit.")
    
    while True:
        user_input = input("\nQuery: ")
        if user_input.lower() == 'exit':
            print("Exiting the system. Goodbye!")
            break
        
        result = system.process(user_input, context="physics_discovery")
        print("\n=== Processing Result ===")
        print(json.dumps(result, indent=2))