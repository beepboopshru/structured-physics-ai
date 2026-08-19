import numpy as np
import random
import time
from typing import Dict, List, Any, Optional
from deepseek_integration import DeepSeekPhysicsClient

class MetaCognition:
    """Metacognitive layer for self-reflection and learning optimization"""
    def __init__(self, use_ai: bool = True):
        self.use_ai = use_ai
        self.ai_client = DeepSeekPhysicsClient() if use_ai else None
        # Metacognitive states
        self.self_awareness = 0.5  # Awareness of system's own knowledge and limitations
        self.confidence = 0.5  # Overall confidence in current understanding
        self.curiosity = 0.7  # Drive to explore new hypotheses and experiments
        
        # Learning parameters
        self.learning_rate = 0.1  # Rate at which the system updates its beliefs
        self.exploration_rate = 0.3  # Tendency to explore vs. exploit
        
        # History tracking
        self.reflection_history = []
        self.insight_history = []
        
    def evaluate_hypothesis(self, hypothesis) -> Dict[str, Any]:
        """Evaluate a hypothesis from a metacognitive perspective"""
        # Calculate confidence in the hypothesis based on its test history
        if hasattr(hypothesis, 'test_results') and hypothesis.test_results:
            # Average accuracy from test results
            accuracies = [result.get('accuracy', 0) for result in hypothesis.test_results]
            avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.5
            
            # Consistency of results
            consistency = 1.0 - np.std(accuracies) if len(accuracies) > 1 else 0.5
            
            # Calculate confidence based on accuracy and consistency
            hypothesis_confidence = 0.7 * avg_accuracy + 0.3 * consistency
        else:
            # No test results yet
            hypothesis_confidence = 0.5
        
        # Update system confidence based on hypothesis evaluation
        self._update_confidence(hypothesis_confidence)
        
        # Generate metacognitive insights
        insights = self._generate_insights(hypothesis)
        
        # Record reflection
        reflection = {
            "time": time.time(),
            "hypothesis_name": hypothesis.name,
            "confidence": hypothesis_confidence,
            "system_confidence": self.confidence,
            "insights": insights
        }
        self.reflection_history.append(reflection)
        
        return {
            "confidence": hypothesis_confidence,
            "self_awareness": self.self_awareness,
            "curiosity": self.curiosity,
            "insights": insights
        }
    
    def suggest_experiment(self, hypothesis) -> Dict[str, Any]:
        """Suggest an experiment to test or refine a hypothesis"""
        # Attempt AI-powered optimization if available
        if self.use_ai and self.ai_client:
            try:
                ai_design = self.ai_client.analyze_experimental_design({
                    'name': hypothesis.name,
                    'formula': hypothesis.formula,
                    'variables': hypothesis.variables
                })
                if 'error' not in ai_design:
                    return self._process_ai_design(ai_design, hypothesis)
            except Exception as e:
                pass

        def _process_ai_design(self, ai_design: Dict[str, Any], hypothesis) -> Dict[str, Any]:
            """Process AI-optimized experimental design"""
            try:
                experiment = {
                    "type": "AI-Optimized",
                    "description": ai_design.get('description', 'AI-enhanced experiment'),
                    "parameters": {
                        "complexity": ai_design.get('complexity', 15.0),
                        "duration": ai_design.get('duration', 2.5)
                    },
                    "variables": hypothesis.variables,
                    "ai_insights": ai_design.get('insights', [])
                }

                if 'parameters' in ai_design:
                    experiment['specific_parameters'] = {
                        param: hypothesis.parameters.get(param, 0) * ai_design['parameters'].get(param, 1.0)
                        for param in hypothesis.parameters
                    }

                return experiment
            except Exception as e:
                return self._generate_fallback_experiment(hypothesis)

        # Fallback to original method
        # Experiment types with varying complexity
        experiment_types = [
            {
                "type": "Simple Measurement",
                "description": "Basic measurement of key variables",
                "parameters": {"complexity": 5.0, "duration": 1.0}
            },
            {
                "type": "Parameter Variation",
                "description": "Systematically vary a parameter to observe effects",
                "parameters": {"complexity": 10.0, "duration": 2.0}
            },
            {
                "type": "Edge Case Testing",
                "description": "Test the hypothesis under extreme conditions",
                "parameters": {"complexity": 15.0, "duration": 3.0}
            },
            {
                "type": "Comparative Analysis",
                "description": "Compare predictions with alternative hypotheses",
                "parameters": {"complexity": 20.0, "duration": 4.0}
            },
            {
                "type": "Novel Scenario",
                "description": "Test in an entirely new scenario",
                "parameters": {"complexity": 25.0, "duration": 5.0}
            }
        ]
        
        # Choose experiment type based on curiosity and exploration rate
        if random.random() < self.exploration_rate:
            # More exploratory - choose more complex experiments
            weights = [0.1, 0.2, 0.3, 0.3, 0.1]
        else:
            # More exploitative - choose simpler experiments
            weights = [0.3, 0.3, 0.2, 0.1, 0.1]
        
        # Adjust weights based on curiosity
        if self.curiosity > 0.7:
            # Higher curiosity favors more complex experiments
            weights = [w * (i+1)/3 for i, w in enumerate(weights)]
            # Normalize weights
            total = sum(weights)
            weights = [w / total for w in weights]
        
        # Choose experiment type
        experiment = random.choices(experiment_types, weights=weights)[0]
        
        # Customize experiment for the specific hypothesis
        experiment["hypothesis"] = hypothesis.name
        experiment["variables"] = hypothesis.variables
        
        # Generate specific experiment parameters based on the hypothesis
        if hasattr(hypothesis, 'parameters') and hypothesis.parameters:
            experiment["specific_parameters"] = {}
            for param_name, param_value in hypothesis.parameters.items():
                # Vary each parameter by ±20%
                variation = random.uniform(-0.2, 0.2) * param_value
                experiment["specific_parameters"][param_name] = param_value + variation
        
        # Update curiosity based on experiment complexity
        complexity_factor = experiment["parameters"]["complexity"] / 25.0  # Normalize to 0-1
        self.curiosity = min(1.0, self.curiosity + 0.05 * complexity_factor)
        
        return experiment
    
    def reflect_on_discovery(self, discovery: Dict[str, Any]) -> Dict[str, Any]:
        """Reflect on a new discovery and its implications"""
        # Extract discovery information
        name = discovery.get("name", "Unknown")
        formula = discovery.get("formula", "")
        accuracy = discovery.get("accuracy", 0.0)
        
        # Generate insights about the discovery
        insights = [
            f"The discovery of {name} expands our understanding of physical laws.",
            f"The formula {formula} has predictive accuracy of {accuracy:.2f}."
        ]
        
        # Add more specific insights based on the discovery name
        if "energy" in name.lower():
            insights.append("This energy-related law may connect to conservation principles.")
        elif "force" in name.lower():
            insights.append("This force law may have implications for dynamics and motion.")
        elif "momentum" in name.lower():
            insights.append("This momentum-related law connects to conservation of momentum.")
        
        # Update metacognitive states based on discovery
        self.self_awareness = min(1.0, self.self_awareness + 0.1)
        self.confidence = min(1.0, self.confidence + 0.1 * accuracy)
        self.curiosity = min(1.0, self.curiosity + 0.05)  # Discovery increases curiosity
        
        # Record insight
        insight = {
            "time": time.time(),
            "discovery": name,
            "insights": insights,
            "self_awareness": self.self_awareness,
            "confidence": self.confidence,
            "curiosity": self.curiosity
        }
        self.insight_history.append(insight)
        
        return {
            "insights": insights,
            "metacognitive_state": {
                "self_awareness": self.self_awareness,
                "confidence": self.confidence,
                "curiosity": self.curiosity
            }
        }
    
    def _update_confidence(self, hypothesis_confidence: float):
        """Update system confidence based on hypothesis evaluation"""
        # Update confidence as weighted average of current confidence and hypothesis confidence
        self.confidence = (1 - self.learning_rate) * self.confidence + self.learning_rate * hypothesis_confidence
        
        # Update self-awareness based on confidence changes
        confidence_change = abs(self.confidence - hypothesis_confidence)
        self.self_awareness = min(1.0, self.self_awareness + 0.05 * confidence_change)
    
    def _generate_insights(self, hypothesis) -> List[str]:
        """Generate metacognitive insights about a hypothesis"""
        insights = []
        
        # Generate insights based on hypothesis properties
        if hasattr(hypothesis, 'name'):
            insights.append(f"Hypothesis '{hypothesis.name}' explores a fundamental relationship.")
        
        if hasattr(hypothesis, 'formula'):
            insights.append(f"The mathematical form '{hypothesis.formula}' suggests a specific pattern.")
        
        if hasattr(hypothesis, 'test_results') and hypothesis.test_results:
            # Analyze trend in test results
            accuracies = [result.get('accuracy', 0) for result in hypothesis.test_results]
            if len(accuracies) > 1:
                if accuracies[-1] > accuracies[0]:
                    insights.append("Test results show improving accuracy over time.")
                elif accuracies[-1] < accuracies[0]:
                    insights.append("Test results show decreasing accuracy over time.")
                else:
                    insights.append("Test results show consistent accuracy over time.")
        
        # Add a random speculative insight
        speculative_insights = [
            "This hypothesis may connect to deeper principles not yet explored.",
            "There might be edge cases where this hypothesis breaks down.",
            "This hypothesis could be generalized to more complex systems.",
            "The mathematical structure suggests symmetry in the underlying physics.",
            "This hypothesis might be a special case of a more general law."
        ]
        insights.append(random.choice(speculative_insights))
        
        return insights
    
    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the metacognitive system"""
        return {
            "self_awareness": self.self_awareness,
            "confidence": self.confidence,
            "curiosity": self.curiosity,
            "learning_rate": self.learning_rate,
            "exploration_rate": self.exploration_rate,
            "reflections": len(self.reflection_history),
            "insights": len(self.insight_history)
        }