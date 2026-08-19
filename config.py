# Configuration file for Structured Physics AI
# Contains settings and credentials for various components

import os
from typing import Dict, Any

# Default configuration
DEFAULT_CONFIG = {
    # Data directories
    "data_dir": "data",
    "experimental_data_dir": "data/experimental",
    "simulated_data_dir": "data/simulated",
    
    # Database settings
    "use_graph_db": False,
    "use_vector_db": False,
    
    # Neo4j settings (graph database)
    "neo4j": {
        "uri": os.environ.get("PHYSICS_NEO4J_URI", "bolt://localhost:7687"),
        "user": os.environ.get("PHYSICS_NEO4J_USER", "neo4j"),
        "password": os.environ.get("PHYSICS_NEO4J_PASSWORD", "")
    },
    
    # Weaviate settings (vector database)
    "weaviate": {
        "url": os.environ.get("PHYSICS_WEAVIATE_URL", "http://localhost:8080"),
        "api_key": os.environ.get("PHYSICS_WEAVIATE_API_KEY", "")
    },
    
    # Simulation settings
    "simulation": {
        "default_resolution": 50,
        "default_time_steps": 100,
        "save_results": True
    },
    
    # Hypothesis generation settings
    "hypothesis": {
        "default_method": "symbolic_regression",
        "default_validation_methods": ["analytic", "numerical"]
    }
}


def load_config(config_file: str = None) -> Dict[str, Any]:
    """Load configuration from a file
    
    Args:
        config_file: Path to the configuration file (JSON or Python)
        
    Returns:
        Dictionary with configuration settings
    """
    config = DEFAULT_CONFIG.copy()
    
    if config_file is not None:
        try:
            # Check if file exists
            if not os.path.exists(config_file):
                print(f"Warning: Configuration file {config_file} not found. Using default configuration.")
                return config
            
            # Load based on file extension
            _, ext = os.path.splitext(config_file)
            
            if ext.lower() == '.json':
                import json
                with open(config_file, 'r') as f:
                    user_config = json.load(f)
                    
            elif ext.lower() == '.py':
                import importlib.util
                spec = importlib.util.spec_from_file_location("config_module", config_file)
                config_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(config_module)
                user_config = config_module.CONFIG
            else:
                print(f"Warning: Unsupported configuration file format: {ext}. Using default configuration.")
                return config
            
            # Update configuration with user settings
            _update_nested_dict(config, user_config)
            print(f"Configuration loaded from {config_file}")
            
        except Exception as e:
            print(f"Error loading configuration: {str(e)}. Using default configuration.")
    
    return config


def _update_nested_dict(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Update a nested dictionary with another dictionary
    
    Args:
        d: Dictionary to update
        u: Dictionary with updates
        
    Returns:
        Updated dictionary
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            _update_nested_dict(d[k], v)
        else:
            d[k] = v
    return d