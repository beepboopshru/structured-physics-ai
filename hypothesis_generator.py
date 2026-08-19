import numpy as np
import random
import time
from typing import Dict, List, Any, Optional
import sympy as sp
from physics_simulation import PhysicsSimulation
from deepseek_integration import DeepSeekPhysicsClient
import random

class Hypothesis:
    """Represents a physics hypothesis with a formula and parameters"""
    def __init__(self, name: str, formula: str, parameters: Dict[str, Any], 
                 variables: List[str], symbolic_formula=None):
        self.name = name
        self.formula = formula  # String representation of the formula
        self.parameters = parameters  # Constants and coefficients
        self.variables = variables  # Variables in the formula
        self.symbolic_formula = symbolic_formula  # SymPy symbolic representation
        self.confidence = 0.5  # Initial confidence in the hypothesis
        self.test_results = []  # History of test results
        
    def test(self, simulation: PhysicsSimulation) -> Dict[str, Any]:
        """Test the hypothesis against simulation data"""
        # Get simulation data
        data = simulation.get_data()
        
        # Calculate predicted values based on the hypothesis
        predictions = self._calculate_predictions(data)
        
        # Compare predictions with actual data
        accuracy = self._evaluate_accuracy(predictions, data)
        
        # Update confidence based on test results
        self._update_confidence(accuracy)
        
        # Record test result
        test_result = {
            "time": time.time(),
            "accuracy": accuracy,
            "confidence": self.confidence
        }
        self.test_results.append(test_result)
        
        return test_result
    
    def _calculate_predictions(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate predicted values based on the hypothesis"""
        # This is a simplified implementation
        # In a real system, this would use the symbolic formula to calculate predictions
        
        predictions = {}
        
        # For each object in the simulation
        for obj_name, obj_data in data.items():
            # Extract relevant data based on the hypothesis variables
            if "position_history" in obj_data and "velocity_history" in obj_data:
                # Example: For a kinetic energy hypothesis
                if "kinetic_energy" in self.name.lower():
                    mass = obj_data["mass"]
                    velocities = obj_data["velocity_history"]
                    
                    # Calculate kinetic energy: KE = 0.5 * m * v^2
                    predicted_energy = 0.5 * mass * np.sum(velocities**2, axis=1)
                    predictions[obj_name] = {"energy": predicted_energy}
                
                # Example: For a gravitational potential energy hypothesis
                elif "potential_energy" in self.name.lower() or "gravitational" in self.name.lower():
                    mass = obj_data["mass"]
                    positions = obj_data["position_history"]
                    
                    # Calculate height (simplified as y-coordinate)
                    heights = positions[:, 1] if positions.shape[1] > 1 else positions[:, 0]
                    
                    # Calculate potential energy: PE = m * g * h
                    g = self.parameters.get("g", 9.81)  # Gravitational acceleration
                    predicted_energy = mass * g * heights
                    predictions[obj_name] = {"energy": predicted_energy}
                
                # Example: For Newton's second law
                elif "newton" in self.name.lower() and "second" in self.name.lower():
                    mass = obj_data["mass"]
                    accelerations = obj_data["acceleration_history"]
                    
                    # Calculate force: F = m * a
                    predicted_forces = mass * accelerations
                    predictions[obj_name] = {"force": predicted_forces}
        
        return predictions
    
    def _evaluate_accuracy(self, predictions: Dict[str, Any], data: Dict[str, Any]) -> float:
        """Evaluate the accuracy of predictions compared to actual data"""
        # This is a simplified implementation
        # In a real system, this would use statistical methods to evaluate accuracy
        
        # For demonstration, return a random accuracy between 0.5 and 1.0
        # In a real system, this would be calculated based on the error between predictions and actual data
        return random.uniform(0.5, 1.0)
    
    def _update_confidence(self, accuracy: float):
        """Update confidence in the hypothesis based on test results"""
        # Simple confidence update rule
        # Increase confidence if accuracy is high, decrease if low
        if accuracy > 0.8:
            self.confidence = min(1.0, self.confidence + 0.1)
        elif accuracy < 0.6:
            self.confidence = max(0.0, self.confidence - 0.1)

class HypothesisGenerator:
    """Generates physics hypotheses for testing"""
    def __init__(self, use_ai: bool = True):
        self.known_laws = self._initialize_known_laws()
        self.generated_hypotheses = []
        self.use_ai = use_ai
        try:
            self.ai_client = DeepSeekPhysicsClient() if use_ai else None
        except Exception as e:
            print(f"Failed to initialize AI client: {e}")
            self.ai_client = None
        
    def generate(self) -> Hypothesis:
        """Generate a new physics hypothesis"""
        # Choose a generation method
        methods = [
            self._generate_ai_hypothesis,
            self._generate_from_known_laws,
            self._generate_by_modification,
            self._generate_by_combination,
            self._generate_random
        ]
        
        # Weight the methods based on how many hypotheses have been generated
        if len(self.generated_hypotheses) < 3:
            # Start with known laws
            method = self._generate_from_known_laws
        else:
            # Choose a method randomly, with higher probability for more creative methods
            # as more hypotheses are generated
            weights = [0.4, 0.3, 0.15, 0.1, 0.05] if self.use_ai else [0.4, 0.3, 0.2, 0.1]
            method = random.choices(methods, weights=weights)[0]
        
        # Generate the hypothesis
        hypothesis = method()
        
        # Add to generated hypotheses list
        self.generated_hypotheses.append(hypothesis)
        
        return hypothesis
    
    def _initialize_known_laws(self) -> List[Dict[str, Any]]:
        """Initialize a list of known physics laws"""
        return [
            {
                "name": "Newton's Second Law",
                "formula": "F = m * a",
                "parameters": {},
                "variables": ["F", "m", "a"],
                "symbolic": sp.sympify("m * a")
            },
            {
                "name": "Kinetic Energy",
                "formula": "KE = 0.5 * m * v^2",
                "parameters": {},
                "variables": ["KE", "m", "v"],
                "symbolic": sp.sympify("0.5 * m * v**2")
            },
            {
                "name": "Gravitational Potential Energy",
                "formula": "PE = m * g * h",
                "parameters": {"g": 9.81},
                "variables": ["PE", "m", "h"],
                "symbolic": sp.sympify("m * g * h")
            },
            {
                "name": "Universal Gravitation",
                "formula": "F = G * m1 * m2 / r^2",
                "parameters": {"G": 6.67430e-11},
                "variables": ["F", "m1", "m2", "r"],
                "symbolic": sp.sympify("G * m1 * m2 / r**2")
            },
            {
                "name": "Conservation of Momentum",
                "formula": "p = m * v",
                "parameters": {},
                "variables": ["p", "m", "v"],
                "symbolic": sp.sympify("m * v")
            }
        ]
    
    def _generate_from_known_laws(self) -> Hypothesis:
        """Generate a hypothesis based on a known physics law"""
        # Choose a random known law
        law = random.choice(self.known_laws)
        
        # Create a hypothesis from the law
        hypothesis = Hypothesis(
            name=law["name"],
            formula=law["formula"],
            parameters=law["parameters"].copy(),
            variables=law["variables"].copy(),
            symbolic_formula=law["symbolic"]
        )
        
        return hypothesis
    
    def _generate_by_modification(self) -> Hypothesis:
        """Generate a hypothesis by modifying an existing one"""
        # If no hypotheses have been generated yet, use a known law
        if not self.generated_hypotheses:
            return self._generate_from_known_laws()
        
        # Choose a random existing hypothesis or known law
        if random.random() < 0.7 and self.generated_hypotheses:
            # Modify a previously generated hypothesis
            base_hypothesis = random.choice(self.generated_hypotheses)
            base_name = base_hypothesis.name
            base_formula = base_hypothesis.formula
            base_parameters = base_hypothesis.parameters.copy()
            base_variables = base_hypothesis.variables.copy()
            base_symbolic = base_hypothesis.symbolic_formula
        else:
            # Modify a known law
            law = random.choice(self.known_laws)
            base_name = law["name"]
            base_formula = law["formula"]
            base_parameters = law["parameters"].copy()
            base_variables = law["variables"].copy()
            base_symbolic = law["symbolic"]
        
        # Choose a modification type
        mod_type = random.choice(["parameter", "exponent", "term"])
        
        if mod_type == "parameter":
            # Modify a parameter value
            if base_parameters:
                param_key = random.choice(list(base_parameters.keys()))
                base_parameters[param_key] *= random.uniform(0.8, 1.2)  # Adjust by ±20%
                new_name = f"Modified {base_name} (Parameter)"
            else:
                # If no parameters, add one
                base_parameters["k"] = random.uniform(0.5, 2.0)
                new_name = f"Modified {base_name} (Added Parameter)"
                base_formula = f"k * ({base_formula})"
        
        elif mod_type == "exponent":
            # Modify an exponent in the formula
            if "^" in base_formula or "**" in base_formula:
                # Find a term with an exponent and modify it
                new_formula = base_formula
                if "^" in base_formula:
                    parts = base_formula.split("^")
                    for i in range(1, len(parts)):
                        try:
                            exp = float(parts[i][0])
                            new_exp = exp + random.choice([-0.5, 0.5])
                            new_formula = new_formula.replace(f"^{exp}", f"^{new_exp}")
                            break
                        except ValueError:
                            continue
                else:  # "**" in base_formula
                    parts = base_formula.split("**")
                    for i in range(1, len(parts)):
                        try:
                            exp = float(parts[i][0])
                            new_exp = exp + random.choice([-0.5, 0.5])
                            new_formula = new_formula.replace(f"**{exp}", f"**{new_exp}")
                            break
                        except ValueError:
                            continue
                base_formula = new_formula
            else:
                # Add an exponent to a variable
                var = random.choice(base_variables)
                base_formula = base_formula.replace(var, f"{var}^{random.choice([0.5, 1.5, 2])}")                
            new_name = f"Modified {base_name} (Exponent)"
        
        else:  # mod_type == "term"
            # Add or remove a term
            if random.random() < 0.7:  # Add a term
                term = random.choice(["+ k", "- k", "* k", "/ k"])
                base_formula = f"({base_formula}) {term}"
                base_parameters["k"] = random.uniform(0.1, 2.0)
                new_name = f"Extended {base_name}"
            else:  # Simplify by removing a term if possible
                if "+" in base_formula or "-" in base_formula:
                    # Find a term to remove
                    if "+" in base_formula:
                        parts = base_formula.split("+")
                        if len(parts) > 1:
                            part_to_remove = random.choice(range(len(parts)))
                            new_formula = "+".join(parts[:part_to_remove] + parts[part_to_remove+1:])
                            base_formula = new_formula
                    elif "-" in base_formula:
                        parts = base_formula.split("-")
                        if len(parts) > 1:
                            part_to_remove = random.choice(range(1, len(parts)))
                            new_formula = "-".join(parts[:part_to_remove] + parts[part_to_remove+1:])
                            base_formula = new_formula
                    new_name = f"Simplified {base_name}"
                else:
                    # Can't simplify, so add a term instead
                    term = random.choice(["+ k", "- k", "* k", "/ k"])
                    base_formula = f"({base_formula}) {term}"
                    base_parameters["k"] = random.uniform(0.1, 2.0)
                    new_name = f"Extended {base_name}"
        
        # Create the modified hypothesis
        hypothesis = Hypothesis(
            name=new_name,
            formula=base_formula,
            parameters=base_parameters,
            variables=base_variables,
            symbolic_formula=None  # Would need to be recalculated based on the new formula
        )
        
        return hypothesis
    
    def _generate_by_combination(self) -> Hypothesis:
        """Generate a hypothesis by combining two existing ones"""
        # Need at least one hypothesis or known law
        sources = self.known_laws.copy()
        for h in self.generated_hypotheses:
            sources.append({
                "name": h.name,
                "formula": h.formula,
                "parameters": h.parameters,
                "variables": h.variables,
                "symbolic": h.symbolic_formula
            })
        
        # Choose two different sources
        if len(sources) < 2:
            # Not enough sources, duplicate one with modification
            source1 = random.choice(sources)
            source2 = source1.copy()
            # Modify a parameter in the duplicate
            if source2["parameters"]:
                param_key = random.choice(list(source2["parameters"].keys()))
                source2["parameters"][param_key] *= random.uniform(0.8, 1.2)
            else:
                source2["parameters"]["k"] = random.uniform(0.5, 2.0)
        else:
            # Choose two different sources
            source1, source2 = random.sample(sources, 2)
        
        # Choose a combination method
        combo_type = random.choice(["add", "multiply", "substitute"])
        
        if combo_type == "add":
            # Add the formulas
            new_name = f"{source1['name']} + {source2['name']}"
            new_formula = f"({source1['formula']}) + ({source2['formula']})"
            new_parameters = {**source1["parameters"], **source2["parameters"]}
            new_variables = list(set(source1["variables"] + source2["variables"]))
        
        elif combo_type == "multiply":
            # Multiply the formulas
            new_name = f"{source1['name']} * {source2['name']}"
            new_formula = f"({source1['formula']}) * ({source2['formula']})"
            new_parameters = {**source1["parameters"], **source2["parameters"]}
            new_variables = list(set(source1["variables"] + source2["variables"]))
        
        else:  # combo_type == "substitute"
            # Substitute a variable from one formula into another
            if len(source1["variables"]) > 1 and len(source2["variables"]) > 0:
                # Choose a variable to substitute
                var_to_replace = random.choice(source1["variables"])
                var_to_use = random.choice(source2["variables"])
                
                # Create the substitution
                new_formula = source1["formula"].replace(var_to_replace, f"({source2['formula']})")                
                new_name = f"{source1['name']} with {source2['name']} substitution"
                new_parameters = {**source1["parameters"], **source2["parameters"]}
                new_variables = list(set(source1["variables"] + source2["variables"]) - {var_to_replace})
            else:
                # Fall back to addition if substitution isn't possible
                new_name = f"{source1['name']} + {source2['name']}"
                new_formula = f"({source1['formula']}) + ({source2['formula']})"
                new_parameters = {**source1["parameters"], **source2["parameters"]}
                new_variables = list(set(source1["variables"] + source2["variables"]))
        
        # Create the combined hypothesis
        hypothesis = Hypothesis(
            name=new_name,
            formula=new_formula,
            parameters=new_parameters,
            variables=new_variables,
            symbolic_formula=None  # Would need to be recalculated based on the new formula
        )
        
        return hypothesis
    
    def _generate_random(self) -> Hypothesis:
        """Generate a completely random hypothesis"""
        # Define possible variables
        possible_vars = ["m", "v", "a", "F", "E", "p", "r", "t", "ω", "θ"]
        
        # Choose a subset of variables
        num_vars = random.randint(2, 4)
        variables = random.sample(possible_vars, num_vars)
        
        # Generate a random formula
        formula_parts = []
        for var in variables:
            # Add the variable with a possible exponent
            exponent = random.choice([1, 2, 0.5])
            if exponent == 1:
                formula_parts.append(var)
            else:
                formula_parts.append(f"{var}^{exponent}")
        
        # Add operations between parts
        formula = formula_parts[0]
        for i in range(1, len(formula_parts)):
            operation = random.choice(["+", "-", "*", "/"])
            formula = f"{formula} {operation} {formula_parts[i]}"
        
        # Add a coefficient
        k = random.uniform(0.1, 10.0)
        formula = f"{k:.2f} * ({formula})"
        
        # Create a name for the hypothesis
        physics_concepts = ["Energy", "Force", "Momentum", "Acceleration", "Velocity", "Interaction"]
        name = f"Random {random.choice(physics_concepts)} Hypothesis"
        
        # Create the random hypothesis
        hypothesis = Hypothesis(
            name=name,
            formula=formula,
            parameters={"k": k},
            variables=variables,
            symbolic_formula=None  # Would need to be calculated from the formula
        )
        
        return hypothesis
    
    def _generate_ai_hypothesis(self) -> Hypothesis:
        """Generate hypothesis using AI client with fallback handling"""
        if not self.ai_client:
            return self._generate_from_known_laws()
    
        try:
            # Get sample simulation data for context
            simulation = PhysicsSimulation()
            simulation.run()
            data = simulation.get_data()
            
            # Get AI-generated hypothesis
            response = self.ai_client.generate_hypothesis(data)
            
            # Create Hypothesis object from response
            return Hypothesis(
                name=response.get('name', 'AI-Generated Hypothesis'),
                formula=response.get('formula', 'F = k * q1 * q2 / r²'),
                parameters=response.get('parameters', {}),
                variables=response.get('variables', ['F', 'q1', 'q2', 'r'])
            )
        except Exception as e:
            print(f"AI hypothesis generation failed: {e}")
            return self._generate_from_known_laws()