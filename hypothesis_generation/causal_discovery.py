# Causal Discovery Module
# Discovers cause-effect relationships in physics data

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
import os
import json

# Try to import PyWhy if available
try:
    import pywhy
    from pywhy.causal_discovery import PC
    import networkx as nx
    PYWHY_AVAILABLE = True
except ImportError:
    PYWHY_AVAILABLE = False
    print("Warning: PyWhy not available. Causal discovery features will be limited.")

class CausalDiscoveryModel:
    """Class for discovering causal relationships in physics data"""
    
    def __init__(self, 
                 alpha: float = 0.05,
                 method: str = "pc",
                 independence_test: str = "gaussian"):
        
        self.available = PYWHY_AVAILABLE
        self.model = None
        self.graph = None
        self.causal_effects = {}
        
        # Parameters
        self.alpha = alpha  # Significance level for independence tests
        self.method = method  # Causal discovery algorithm
        self.independence_test = independence_test  # Type of independence test
        
        print("Causal Discovery Model initialized.")
    
    def fit(self, X: np.ndarray, variable_names: List[str] = None) -> Dict[str, Any]:
        """Fit the causal discovery model to data
        
        Args:
            X: Data array of shape (n_samples, n_features)
            variable_names: Names of variables (optional)
            
        Returns:
            Dictionary with discovery results
        """
        if not self.available:
            return {"status": "error", "message": "PyWhy not available"}
        
        # Set default variable names if not provided
        if variable_names is None:
            variable_names = [f"x{i}" for i in range(X.shape[1])]
        
        self.variable_names = variable_names
        
        try:
            # Create and fit the model based on method
            if self.method == "pc":
                self.model = PC(alpha=self.alpha)
                self.graph = self.model.fit(X)
            else:
                # Default to PC algorithm
                self.model = PC(alpha=self.alpha)
                self.graph = self.model.fit(X)
            
            # Extract causal relationships
            self._extract_causal_relationships()
            
            return {
                "status": "success",
                "causal_graph": self.get_causal_graph(),
                "causal_effects": self.causal_effects,
                "n_edges": self.graph.number_of_edges() if self.graph else 0
            }
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def _extract_causal_relationships(self) -> None:
        """Extract causal relationships from the discovered graph"""
        if not self.available or self.graph is None:
            return
        
        # Convert to NetworkX graph for easier manipulation
        nx_graph = nx.DiGraph()
        
        # Add nodes with labels
        for i, name in enumerate(self.variable_names):
            nx_graph.add_node(i, name=name)
        
        # Add edges from the causal graph
        for i, j in self.graph.edges():
            nx_graph.add_edge(i, j)
        
        # Store the NetworkX graph
        self.nx_graph = nx_graph
        
        # Extract direct causal effects
        self.causal_effects = {}
        for i, j in nx_graph.edges():
            cause = self.variable_names[i]
            effect = self.variable_names[j]
            self.causal_effects[(cause, effect)] = {
                "direct": True,
                "strength": 1.0  # Placeholder for effect strength
            }
    
    def get_causal_graph(self) -> Dict[str, Any]:
        """Get the discovered causal graph in a structured format
        
        Returns:
            Dictionary representation of the causal graph
        """
        if not self.available or self.graph is None:
            return {"nodes": [], "edges": []}
        
        # Create a structured representation of the graph
        nodes = []
        for i, name in enumerate(self.variable_names):
            nodes.append({"id": i, "name": name})
        
        edges = []
        if hasattr(self, 'nx_graph'):
            for i, j in self.nx_graph.edges():
                edges.append({
                    "source": i,
                    "target": j,
                    "source_name": self.variable_names[i],
                    "target_name": self.variable_names[j]
                })
        
        return {"nodes": nodes, "edges": edges}
    
    def get_causes(self, variable: str) -> List[str]:
        """Get the direct causes of a variable
        
        Args:
            variable: Name of the variable
            
        Returns:
            List of variables that directly cause the given variable
        """
        if not self.available or not hasattr(self, 'nx_graph') or variable not in self.variable_names:
            return []
        
        # Find the node index
        var_idx = self.variable_names.index(variable)
        
        # Get predecessors (causes)
        causes = []
        for pred in self.nx_graph.predecessors(var_idx):
            causes.append(self.variable_names[pred])
        
        return causes
    
    def get_effects(self, variable: str) -> List[str]:
        """Get the direct effects of a variable
        
        Args:
            variable: Name of the variable
            
        Returns:
            List of variables directly affected by the given variable
        """
        if not self.available or not hasattr(self, 'nx_graph') or variable not in self.variable_names:
            return []
        
        # Find the node index
        var_idx = self.variable_names.index(variable)
        
        # Get successors (effects)
        effects = []
        for succ in self.nx_graph.successors(var_idx):
            effects.append(self.variable_names[succ])
        
        return effects
    
    def estimate_causal_effect(self, cause: str, effect: str, X: np.ndarray = None) -> Dict[str, Any]:
        """Estimate the causal effect of one variable on another
        
        Args:
            cause: Name of the cause variable
            effect: Name of the effect variable
            X: Data array (optional, if not provided uses training data)
            
        Returns:
            Dictionary with effect estimation
        """
        if not self.available or not hasattr(self, 'nx_graph'):
            return {"effect": 0.0, "significant": False}
        
        # Check if variables exist
        if cause not in self.variable_names or effect not in self.variable_names:
            return {"effect": 0.0, "significant": False, "error": "Variable not found"}
        
        # Find the node indices
        cause_idx = self.variable_names.index(cause)
        effect_idx = self.variable_names.index(effect)
        
        # Check if there's a direct causal relationship
        direct_effect = self.nx_graph.has_edge(cause_idx, effect_idx)
        
        # Check if there's a path from cause to effect
        has_path = nx.has_path(self.nx_graph, cause_idx, effect_idx)
        
        # For a proper causal effect estimation, we would need to implement
        # methods like do-calculus, adjustment formula, or instrumental variables
        # This is a simplified placeholder
        effect_estimate = 1.0 if direct_effect else 0.5 if has_path else 0.0
        
        return {
            "effect": effect_estimate,
            "significant": effect_estimate > 0,
            "direct": direct_effect,
            "path": has_path
        }
    
    def visualize(self, save_path: str = None) -> plt.Figure:
        """Visualize the causal graph
        
        Args:
            save_path: Path to save the visualization (optional)
            
        Returns:
            Matplotlib figure object
        """
        if not self.available or not hasattr(self, 'nx_graph'):
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No causal graph available", 
                   ha='center', va='center')
            return fig
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Draw the graph
        pos = nx.spring_layout(self.nx_graph, seed=42)  # Positions for nodes
        
        # Draw nodes
        nx.draw_networkx_nodes(self.nx_graph, pos, ax=ax, 
                              node_color='lightblue', node_size=500, alpha=0.8)
        
        # Draw edges
        nx.draw_networkx_edges(self.nx_graph, pos, ax=ax, 
                              arrowstyle='->', arrowsize=15, 
                              edge_color='gray', width=1.5)
        
        # Draw labels
        labels = {i: self.variable_names[i] for i in range(len(self.variable_names))}
        nx.draw_networkx_labels(self.nx_graph, pos, labels=labels, 
                               font_size=12, font_weight='bold')
        
        # Set title and remove axis
        ax.set_title("Causal Graph", fontsize=15)
        ax.axis('off')
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def save_model(self, filepath: str) -> Dict[str, Any]:
        """Save the causal discovery model
        
        Args:
            filepath: Path to save the model
            
        Returns:
            Dictionary with save status
        """
        if not self.available or not hasattr(self, 'nx_graph'):
            return {"status": "error", "message": "No model to save"}
        
        try:
            # Create a dictionary with model information
            model_data = {
                "variable_names": self.variable_names,
                "causal_graph": self.get_causal_graph(),
                "causal_effects": self.causal_effects,
                "parameters": {
                    "alpha": self.alpha,
                    "method": self.method,
                    "independence_test": self.independence_test
                }
            }
            
            # Save to JSON file
            with open(filepath, 'w') as f:
                json.dump(model_data, f, indent=2)
            
            return {"status": "success", "message": f"Model saved to {filepath}"}
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @classmethod
    def load_model(cls, filepath: str) -> 'CausalDiscoveryModel':
        """Load a previously saved causal model
        
        Args:
            filepath: Path to the saved model file
            
        Returns:
            Loaded CausalDiscoveryModel instance
        """
        if not PYWHY_AVAILABLE:
            print("PyWhy not available. Cannot load model.")
            return cls()
        
        try:
            # Load model data
            with open(filepath, 'r') as f:
                model_data = json.load(f)
            
            # Create new model with saved parameters
            model = cls(
                alpha=model_data["parameters"]["alpha"],
                method=model_data["parameters"]["method"],
                independence_test=model_data["parameters"]["independence_test"]
            )
            
            # Restore variable names
            model.variable_names = model_data["variable_names"]
            
            # Recreate graph from edges
            model.nx_graph = nx.DiGraph()
            
            # Add nodes
            for node in model_data["causal_graph"]["nodes"]:
                model.nx_graph.add_node(node["id"], name=node["name"])
            
            # Add edges
            for edge in model_data["causal_graph"]["edges"]:
                model.nx_graph.add_edge(edge["source"], edge["target"])
            
            # Restore causal effects
            model.causal_effects = model_data["causal_effects"]
            
            return model
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return cls()