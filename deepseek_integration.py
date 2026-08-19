"""
DeepSeek V3 Base Integration Module
Provides natural language processing capabilities for physics AI system
"""

import os
from typing import Dict, Any, Optional, List
import requests
import json

class DeepSeekV3:
    """Class for interacting with DeepSeek V3 Base model"""
    
    def __init__(self, api_key: str = None):
        """Initialize with optional API key"""
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = "https://api.deepseek.com/v3/base"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}" if self.api_key else ""
        }
    
    def query(self, prompt: str, max_tokens: int = 200, temperature: float = 0.7) -> Dict[str, Any]:
        """
        Query the DeepSeek V3 Base model
        
        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-1)
            
        Returns:
            Dictionary containing model response
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                data=json.dumps(payload)
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def explain_physics_concept(self, concept: str, level: str = "intermediate") -> str:
        """
        Get natural language explanation of a physics concept
        
        Args:
            concept: Physics concept to explain
            level: Explanation level (basic, intermediate, advanced)
            
        Returns:
            Natural language explanation
        """
        prompt = f"Explain the physics concept of {concept} at {level} level with mathematical formulations where appropriate."
        result = self.query(prompt)
        return result.get("text", "Explanation not available")
    
    def generate_hypothesis(self, observations: List[str]) -> str:
        """
        Generate physics hypotheses from observations
        
        Args:
            observations: List of observation statements
            
        Returns:
            Generated hypothesis
        """
        obs_text = "\n".join(f"- {obs}" for obs in observations)
        prompt = f"Based on these physics observations:\n{obs_text}\nGenerate a plausible scientific hypothesis that could explain them."
        result = self.query(prompt, max_tokens=300)
        return result.get("text", "Hypothesis generation failed")
    
    def evaluate_equation(self, equation: str, context: str = "") -> Dict[str, Any]:
        """
        Evaluate a physics equation with natural language feedback
        
        Args:
            equation: Mathematical equation to evaluate
            context: Additional context about the equation
            
        Returns:
            Dictionary with evaluation results
        """
        prompt = f"Evaluate this physics equation: {equation}"
        if context:
            prompt += f"\nContext: {context}"
            
        prompt += "\nProvide feedback on dimensional consistency, physical meaning, and potential applications."
        
        result = self.query(prompt, max_tokens=400)
        return {
            "evaluation": result.get("text", "Evaluation failed"),
            "raw_response": result
        }