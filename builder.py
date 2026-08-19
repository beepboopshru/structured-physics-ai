import json
from typing import Dict, List, Any, Optional
from hypothesis_generator import Hypothesis
from deepseek_integration import DeepSeekPhysicsClient
from physics_simulation import PhysicsSimulation

class AILabBuilder:
    """Builds AI labs based on generated hypotheses"""
    
    def __init__(self, knowledge_base_path: str = "knowledge_base.json"):
        self.knowledge_base_path = knowledge_base_path
        self.ai_client = DeepSeekPhysicsClient()
        self.load_knowledge_base()
    
    def load_knowledge_base(self) -> None:
        """Load the knowledge base from file"""
        try:
            with open(self.knowledge_base_path, 'r') as f:
                self.knowledge_base = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.knowledge_base = {
                "physics_concepts": [],
                "simulation_templates": [],
                "experiment_designs": []
            }
    
    def save_knowledge_base(self) -> None:
        """Save the knowledge base to file"""
        with open(self.knowledge_base_path, 'w') as f:
            json.dump(self.knowledge_base, f, indent=2)
    
    def build_lab_from_hypothesis(self, hypothesis: Hypothesis) -> Dict[str, Any]:
        """Construct an AI lab based on a hypothesis"""
        # Get relevant knowledge from knowledge base
        relevant_concepts = self._find_relevant_concepts(hypothesis)
        
        # Get AI-optimized experimental design
        experimental_design = self.ai_client.analyze_experimental_design({
            "hypothesis": hypothesis.formula,
            "parameters": hypothesis.parameters,
            "variables": hypothesis.variables
        })
        
        # Build simulation parameters
        simulation_params = self._build_simulation_params(
            hypothesis, 
            relevant_concepts, 
            experimental_design
        )
        
        # Create lab configuration
        lab_config = {
            "hypothesis": hypothesis.formula,
            "simulation_parameters": simulation_params,
            "experimental_design": experimental_design,
            "knowledge_references": relevant_concepts,
            "created_at": time.time()
        }
        
        # Save to knowledge base
        self.knowledge_base["experiment_designs"].append(lab_config)
        self.save_knowledge_base()
        
        return lab_config
    
    def _find_relevant_concepts(self, hypothesis: Hypothesis) -> List[Dict[str, Any]]:
        """Find relevant physics concepts from knowledge base"""
        relevant = []
        for concept in self.knowledge_base["physics_concepts"]:
            if any(var in concept["variables"] for var in hypothesis.variables):
                relevant.append(concept)
        return relevant
    
    def _build_simulation_params(self, 
                               hypothesis: Hypothesis, 
                               concepts: List[Dict[str, Any]], 
                               design: Dict[str, Any]) -> Dict[str, Any]:
        """Build simulation parameters based on hypothesis and design"""
        params = {
            "duration": design.get("duration", 10.0),
            "time_step": design.get("time_step", 0.01),
            "objects": [],
            "forces": [],
            "initial_conditions": {}
        }
        
        # Add objects based on hypothesis variables
        for var in hypothesis.variables:
            if var.startswith("m"):  # Mass variables
                params["objects"].append({
                    "name": f"object_{len(params['objects']) + 1}",
                    "mass": 1.0,
                    "position": [0.0, 0.0, 0.0],
                    "velocity": [0.0, 0.0, 0.0]
                })
        
        # Add forces based on hypothesis
        if "F" in hypothesis.variables:
            params["forces"].append({
                "type": "custom",
                "formula": hypothesis.formula,
                "parameters": hypothesis.parameters
            })
        
        return params

class LabDirector:
    """Coordinates between hypothesis generation and lab building"""
    
    def __init__(self):
        self.hypothesis_generator = HypothesisGenerator()
        self.lab_builder = AILabBuilder()
    
    def create_new_lab(self) -> Dict[str, Any]:
        """Generate a hypothesis and build a corresponding lab"""
        hypothesis = self.hypothesis_generator.generate()
        lab_config = self.lab_builder.build_lab_from_hypothesis(hypothesis)
        return lab_config
    
    def run_lab(self, lab_config: Dict[str, Any]) -> PhysicsSimulation:
        """Run a simulation based on lab configuration"""
        simulation = PhysicsSimulation(**lab_config["simulation_parameters"])
        simulation.run()
        return simulation