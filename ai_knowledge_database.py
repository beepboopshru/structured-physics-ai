# ai_knowledge_database.py
# AI-powered knowledge database for physics using OpenRouter

import os
import json
import time
from typing import Dict, List, Any, Optional, Tuple
from openrouter_integration import OpenRouterPhysicsClient

class AIKnowledgeDatabase:
    """AI-powered knowledge database for physics using OpenRouter
    
    This class replaces hardcoded physics laws and experiments with an AI-powered
    knowledge retrieval system that uses OpenRouter's API to access large language models.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "anthropic/claude-3-opus"):
        self.api_client = OpenRouterPhysicsClient(api_key=api_key, model=model)
        self.cache = {}  # Cache for storing previous queries
        self.query_history = []  # History of all queries made
        
    def get_physics_law(self, law_name: str) -> Dict[str, Any]:
        """Retrieve information about a physics law using AI
        
        Args:
            law_name: Name of the physics law to retrieve
            
        Returns:
            Dictionary containing information about the physics law
        """
        query = f"Provide detailed information about the physics law known as '{law_name}'. Include its mathematical formulation, variables, domain of applicability, and historical context."
        
        # Check cache first
        cache_key = f"law:{law_name}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Query the AI
        response = self.api_client.query_physics_knowledge(query)
        
        if "error" in response:
            return {"error": response["error"], "name": law_name}
        
        # Process and structure the response
        law_info = {
            "name": law_name,
            "description": response.get("content", ""),
            "retrieved_time": time.time(),
            "source": "ai",
            "model": response.get("model", self.api_client.model)
        }
        
        # Cache the result
        self.cache[cache_key] = law_info
        
        # Record in history
        self.query_history.append({
            "time": time.time(),
            "type": "law_retrieval",
            "query": law_name,
            "success": "error" not in response
        })
        
        return law_info
    
    def get_experiment_template(self, experiment_type: str) -> Dict[str, Any]:
        """Retrieve an experiment template using AI
        
        Args:
            experiment_type: Type of experiment to retrieve
            
        Returns:
            Dictionary containing the experiment template
        """
        query = f"Provide a detailed template for conducting a '{experiment_type}' experiment in physics. Include the experimental setup, variables to control, measurements to take, and expected outcomes."
        
        # Check cache first
        cache_key = f"experiment:{experiment_type}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Query the AI
        response = self.api_client.query_physics_knowledge(query)
        
        if "error" in response:
            return {"error": response["error"], "type": experiment_type}
        
        # Process and structure the response
        experiment_template = {
            "type": experiment_type,
            "description": response.get("content", ""),
            "retrieved_time": time.time(),
            "source": "ai",
            "model": response.get("model", self.api_client.model)
        }
        
        # Cache the result
        self.cache[cache_key] = experiment_template
        
        # Record in history
        self.query_history.append({
            "time": time.time(),
            "type": "experiment_retrieval",
            "query": experiment_type,
            "success": "error" not in response
        })
        
        return experiment_template
    
    def generate_hypothesis(self, simulation_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a hypothesis based on simulation data using AI
        
        Args:
            simulation_data: Data from a physics simulation
            
        Returns:
            Dictionary containing the generated hypothesis
        """
        response = self.api_client.generate_hypothesis(simulation_data)
        
        if "error" in response:
            return {"error": response["error"]}
        
        # Record in history
        self.query_history.append({
            "time": time.time(),
            "type": "hypothesis_generation",
            "data_size": len(str(simulation_data)),
            "success": "error" not in response
        })
        
        return {
            "content": response.get("content", ""),
            "generated_time": time.time(),
            "source": "ai",
            "model": response.get("model", self.api_client.model),
            "confidence": 0.8  # Default confidence for AI-generated hypotheses
        }
    
    def validate_hypothesis(self, hypothesis: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a hypothesis using AI
        
        Args:
            hypothesis: The hypothesis to validate
            
        Returns:
            Dictionary containing the validation results
        """
        query = f"Evaluate the following physics hypothesis for validity, consistency with established physics principles, and potential experimental tests:\n\n{json.dumps(hypothesis, indent=2)}"
        
        response = self.api_client.query_physics_knowledge(query)
        
        if "error" in response:
            return {"error": response["error"]}
        
        # Record in history
        self.query_history.append({
            "time": time.time(),
            "type": "hypothesis_validation",
            "hypothesis_name": hypothesis.get("name", "Unnamed"),
            "success": "error" not in response
        })
        
        return {
            "content": response.get("content", ""),
            "validated_time": time.time(),
            "source": "ai",
            "model": response.get("model", self.api_client.model)
        }
    
    def get_related_concepts(self, concept: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Retrieve related physics concepts using AI
        
        Args:
            concept: The physics concept to find related concepts for
            limit: Maximum number of related concepts to return
            
        Returns:
            List of dictionaries containing related concepts
        """
        query = f"List and briefly explain {limit} physics concepts that are closely related to '{concept}'."
        
        # Check cache first
        cache_key = f"related:{concept}:{limit}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Query the AI
        response = self.api_client.query_physics_knowledge(query)
        
        if "error" in response:
            return [{"error": response["error"]}]
        
        # Process and structure the response
        related_concepts = {
            "concept": concept,
            "related": response.get("content", ""),
            "retrieved_time": time.time(),
            "source": "ai",
            "model": response.get("model", self.api_client.model)
        }
        
        # Cache the result
        self.cache[cache_key] = related_concepts
        
        # Record in history
        self.query_history.append({
            "time": time.time(),
            "type": "related_concepts",
            "query": concept,
            "success": "error" not in response
        })
        
        return related_concepts
    
    def clear_cache(self):
        """Clear the query cache"""
        self.cache = {}
        
    def get_query_history(self) -> List[Dict[str, Any]]:
        """Get the history of all queries made"""
        return self.query_history