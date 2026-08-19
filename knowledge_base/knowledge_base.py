# Unified Knowledge Base Module
# Integrates all knowledge components into a single interface

import os
import json
from typing import Dict, List, Any, Optional, Tuple, Union

from .experimental_data import ExperimentalDataManager
from .symbolic_knowledge import SymbolicKnowledgeManager
from .graph_knowledge import GraphKnowledgeManager
from .vector_search import VectorSearchManager
from .simulated_data import SimulatedDataManager

class PhysicsKnowledgeBase:
    """Unified interface for the physics knowledge base
    
    Integrates experimental data, symbolic knowledge, graph knowledge,
    and vector search into a single interface.
    """
    
    def __init__(self, 
                 data_dir: str = "data",
                 use_graph_db: bool = False,
                 use_vector_db: bool = False,
                 neo4j_uri: str = None,
                 neo4j_user: str = None,
                 neo4j_password: str = None,
                 weaviate_url: str = None,
                 weaviate_api_key: str = None):
        
        # Initialize components
        self.experimental_data = ExperimentalDataManager(data_dir=data_dir)
        self.symbolic_knowledge = SymbolicKnowledgeManager()
        self.graph_knowledge = GraphKnowledgeManager(
            use_neo4j=use_graph_db,
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password
        )
        self.vector_search = VectorSearchManager(
            use_weaviate=use_vector_db,
            weaviate_url=weaviate_url,
            weaviate_api_key=weaviate_api_key
        )
        self.simulated_data = SimulatedDataManager(data_dir=os.path.join(data_dir, "simulated"))
        
        # Initialize common knowledge
        self.symbolic_knowledge.initialize_common_equations()
        
        print("Physics Knowledge Base initialized with all components.")
    
    def search(self, query: str, search_type: str = "semantic", **kwargs) -> List[Dict[str, Any]]:
        """Search the knowledge base
        
        Args:
            query: Search query string
            search_type: Type of search to perform ("semantic", "graph", "symbolic")
            **kwargs: Additional search parameters
            
        Returns:
            List of search results
        """
        if search_type == "semantic":
            # Semantic search using vector embeddings
            return self.vector_search.search(query, **kwargs)
        elif search_type == "graph":
            # Graph search using node properties
            return self.graph_knowledge.search_nodes(query, **kwargs)
        elif search_type == "symbolic":
            # Search for equations by name or tag
            equations = self.symbolic_knowledge.list_equations(tag=query)
            return [self.symbolic_knowledge.get_equation(eq) for eq in equations]
        else:
            return [{"error": f"Unknown search type: {search_type}"}]
    
    def add_concept(self, name: str, description: str, domain: str = None, tags: List[str] = None) -> Dict[str, Any]:
        """Add a physics concept to the knowledge base
        
        Args:
            name: Name of the concept
            description: Description of the concept
            domain: Physics domain the concept belongs to
            tags: List of tags for the concept
            
        Returns:
            Dictionary with the concept's information
        """
        if tags is None:
            tags = []
        
        # Create a unique ID for the concept
        concept_id = name.lower().replace(" ", "_")
        
        # Add to graph knowledge
        node_props = self.graph_knowledge.add_node(
            id=concept_id,
            name=name,
            type="concept",
            description=description,
            domain=domain,
            tags=tags
        )
        
        # Add to vector search
        self.vector_search.add_document(
            doc_id=concept_id,
            text=description,
            metadata={
                "name": name,
                "domain": domain,
                "tags": tags,
                "type": "concept"
            }
        )
        
        return {
            "id": concept_id,
            "name": name,
            "description": description,
            "domain": domain,
            "tags": tags
        }
    
    def add_equation(self, name: str, equation_str: str, latex: str = None, description: str = None, tags: List[str] = None) -> Dict[str, Any]:
        """Add a physics equation to the knowledge base
        
        Args:
            name: Name of the equation
            equation_str: String representation of the equation
            latex: LaTeX representation of the equation
            description: Description of the equation
            tags: List of tags for the equation
            
        Returns:
            Dictionary with the equation's information
        """
        if tags is None:
            tags = []
        if description is None:
            description = f"Equation for {name}"
        
        # Add to symbolic knowledge
        # Note: In a real implementation, we would parse equation_str to a SymPy expression
        # For now, we'll just store it as a string
        equation_data = {
            "equation": equation_str,
            "description": description,
            "tags": tags,
            "latex": latex or equation_str
        }
        
        # Create a unique ID for the equation
        equation_id = name.lower().replace(" ", "_")
        
        # Add to vector search
        self.vector_search.add_document(
            doc_id=equation_id,
            text=description,
            metadata={
                "name": name,
                "latex": latex or equation_str,
                "tags": tags,
                "type": "equation"
            }
        )
        
        return {
            "id": equation_id,
            "name": name,
            **equation_data
        }
    
    def add_relationship(self, source: str, target: str, relationship_type: str, **properties) -> Dict[str, Any]:
        """Add a relationship between two concepts
        
        Args:
            source: ID or name of the source concept
            target: ID or name of the target concept
            relationship_type: Type of relationship
            **properties: Additional properties for the relationship
            
        Returns:
            Dictionary with the relationship's information
        """
        # Convert names to IDs if necessary
        source_id = source.lower().replace(" ", "_") if " " in source else source
        target_id = target.lower().replace(" ", "_") if " " in target else target
        
        # Add to graph knowledge
        return self.graph_knowledge.add_relationship(
            source=source_id,
            target=target_id,
            type=relationship_type,
            **properties
        )
    
    def get_experimental_data(self, dataset_name: str) -> Dict[str, Any]:
        """Get experimental data by name
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with the dataset's information
        """
        return self.experimental_data.get_dataset(dataset_name)
    
    def visualize_knowledge_graph(self, output_file: str = "physics_knowledge_graph.png", node_types: List[str] = None) -> str:
        """Visualize the knowledge graph
        
        Args:
            output_file: Path to save the visualization
            node_types: List of node types to include
            
        Returns:
            Path to the saved visualization file
        """
        return self.graph_knowledge.visualize(output_file=output_file, node_types=node_types)
    
    def export_knowledge(self, output_dir: str) -> Dict[str, str]:
        """Export all knowledge to files
        
        Args:
            output_dir: Directory to save the exported files
            
        Returns:
            Dictionary with paths to the exported files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        exported_files = {}
        
        # Export graph knowledge
        graph_file = os.path.join(output_dir, "knowledge_graph.json")
        exported_files["graph"] = self.graph_knowledge.export_to_json(graph_file)
        
        # Export visualization
        viz_file = os.path.join(output_dir, "knowledge_graph.png")
        exported_files["visualization"] = self.graph_knowledge.visualize(viz_file)
        
        return exported_files
    
    def close(self) -> None:
        """Close connections to external services"""
        self.graph_knowledge.close()
        self.vector_search.close()