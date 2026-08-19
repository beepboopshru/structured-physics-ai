# Graph Knowledge Module
# Represents physics concepts and relationships as a knowledge graph

import os
import json
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union

# Try to import Neo4j if available
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    print("Warning: Neo4j driver not available. Graph database features will be limited.")

class GraphKnowledgeManager:
    """Class for managing physics knowledge as a graph"""
    
    def __init__(self, use_neo4j: bool = False, neo4j_uri: str = None, neo4j_user: str = None, neo4j_password: str = None):
        # Initialize NetworkX graph for in-memory representation
        self.graph = nx.DiGraph()
        
        # Neo4j connection settings
        self.use_neo4j = use_neo4j and NEO4J_AVAILABLE
        self.neo4j_driver = None
        
        if self.use_neo4j:
            if not all([neo4j_uri, neo4j_user, neo4j_password]):
                print("Warning: Neo4j credentials incomplete. Using in-memory graph only.")
                self.use_neo4j = False
            else:
                try:
                    self.neo4j_driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
                    print("Connected to Neo4j database.")
                except Exception as e:
                    print(f"Error connecting to Neo4j: {str(e)}")
                    self.use_neo4j = False
        
        # Initialize with basic physics ontology
        self._initialize_basic_ontology()
        
        print("Graph Knowledge Manager initialized.")
    
    def _initialize_basic_ontology(self) -> None:
        """Initialize the graph with a comprehensive physics ontology"""
        # Add main physics domains as nodes
        domains = [
            {"id": "classical_mechanics", "name": "Classical Mechanics", "type": "domain"},
            {"id": "electromagnetism", "name": "Electromagnetism", "type": "domain"},
            {"id": "thermodynamics", "name": "Thermodynamics", "type": "domain"},
            {"id": "quantum_mechanics", "name": "Quantum Mechanics", "type": "domain"},
            {"id": "relativity", "name": "Relativity", "type": "domain"},
            {"id": "nuclear_physics", "name": "Nuclear Physics", "type": "domain"},
            {"id": "particle_physics", "name": "Particle Physics", "type": "domain"},
            {"id": "optics", "name": "Optics", "type": "domain"},
            {"id": "fluid_dynamics", "name": "Fluid Dynamics", "type": "domain"},
            {"id": "astrophysics", "name": "Astrophysics", "type": "domain"},
            {"id": "condensed_matter", "name": "Condensed Matter Physics", "type": "domain"}
        ]
        
        # Add fundamental concepts
        concepts = [
            {"id": "force", "name": "Force", "type": "concept"},
            {"id": "energy", "name": "Energy", "type": "concept"},
            {"id": "momentum", "name": "Momentum", "type": "concept"},
            {"id": "mass", "name": "Mass", "type": "concept"},
            {"id": "charge", "name": "Electric Charge", "type": "concept"},
            {"id": "field", "name": "Field", "type": "concept"},
            {"id": "wave", "name": "Wave", "type": "concept"},
            {"id": "particle", "name": "Particle", "type": "concept"},
            {"id": "symmetry", "name": "Symmetry", "type": "concept"},
            {"id": "conservation", "name": "Conservation Law", "type": "concept"},
            {"id": "spin", "name": "Spin", "type": "concept"},
            {"id": "entanglement", "name": "Quantum Entanglement", "type": "concept"},
            {"id": "superposition", "name": "Quantum Superposition", "type": "concept"},
            {"id": "tensor", "name": "Tensor", "type": "concept"},
            {"id": "lagrangian", "name": "Lagrangian", "type": "concept"},
            {"id": "hamiltonian", "name": "Hamiltonian", "type": "concept"},
            {"id": "entropy", "name": "Entropy", "type": "concept"},
            {"id": "information", "name": "Information", "type": "concept"}
        ]
        
        # Add nodes to graph
        for domain in domains:
            self.add_node(**domain)
        
        for concept in concepts:
            self.add_node(**concept)
        
        # Add relationships between domains and concepts
        relationships = [
            {"source": "classical_mechanics", "target": "force", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "energy", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "momentum", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "mass", "type": "INCLUDES"},
            {"source": "electromagnetism", "target": "charge", "type": "INCLUDES"},
            {"source": "electromagnetism", "target": "field", "type": "INCLUDES"},
            {"source": "quantum_mechanics", "target": "wave", "type": "INCLUDES"},
            {"source": "quantum_mechanics", "target": "particle", "type": "INCLUDES"},
            {"source": "particle_physics", "target": "symmetry", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "conservation", "type": "INCLUDES"},
            {"source": "energy", "target": "conservation", "type": "INSTANCE_OF"},
            {"source": "momentum", "target": "conservation", "type": "INSTANCE_OF"},
            {"source": "quantum_mechanics", "target": "spin", "type": "INCLUDES"},
            {"source": "quantum_mechanics", "target": "entanglement", "type": "INCLUDES"},
            {"source": "quantum_mechanics", "target": "superposition", "type": "INCLUDES"},
            {"source": "relativity", "target": "tensor", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "lagrangian", "type": "INCLUDES"},
            {"source": "classical_mechanics", "target": "hamiltonian", "type": "INCLUDES"},
            {"source": "thermodynamics", "target": "entropy", "type": "INCLUDES"},
            {"source": "information", "target": "entropy", "type": "RELATED_TO"},
            {"source": "optics", "target": "wave", "type": "INCLUDES"},
            {"source": "fluid_dynamics", "target": "field", "type": "INCLUDES"},
            {"source": "astrophysics", "target": "energy", "type": "INCLUDES"},
            {"source": "condensed_matter", "target": "particle", "type": "INCLUDES"}
        ]
        
        for rel in relationships:
            self.add_relationship(**rel)
        
        print("Basic physics ontology initialized.")
    
    def add_node(self, id: str, name: str, type: str, **properties) -> Dict[str, Any]:
        """Add a node to the knowledge graph
        
        Args:
            id: Unique identifier for the node
            name: Human-readable name
            type: Type of node (e.g., 'concept', 'law', 'particle')
            **properties: Additional properties for the node
            
        Returns:
            Dictionary with the node's information
        """
        # Create node properties
        node_props = {
            "id": id,
            "name": name,
            "type": type,
            **properties
        }
        
        # Add to NetworkX graph
        self.graph.add_node(id, **node_props)
        
        # Add to Neo4j if enabled
        if self.use_neo4j:
            self._neo4j_add_node(id, node_props)
        
        return node_props
    
    def add_relationship(self, source: str, target: str, type: str, **properties) -> Dict[str, Any]:
        """Add a relationship between two nodes
        
        Args:
            source: ID of the source node
            target: ID of the target node
            type: Type of relationship (e.g., 'INCLUDES', 'CAUSES')
            **properties: Additional properties for the relationship
            
        Returns:
            Dictionary with the relationship's information
        """
        # Check if nodes exist
        if source not in self.graph.nodes or target not in self.graph.nodes:
            return {"error": "Source or target node not found"}
        
        # Create relationship properties
        rel_props = {
            "type": type,
            **properties
        }
        
        # Add to NetworkX graph
        self.graph.add_edge(source, target, **rel_props)
        
        # Add to Neo4j if enabled
        if self.use_neo4j:
            self._neo4j_add_relationship(source, target, type, properties)
        
        return {
            "source": source,
            "target": target,
            **rel_props
        }
    
    def get_node(self, id: str) -> Optional[Dict[str, Any]]:
        """Get a node by ID
        
        Args:
            id: ID of the node
            
        Returns:
            Dictionary with the node's properties if found, None otherwise
        """
        if id in self.graph.nodes:
            return dict(self.graph.nodes[id])
        return None
    
    def get_relationships(self, source: str = None, target: str = None, type: str = None) -> List[Dict[str, Any]]:
        """Get relationships, optionally filtered by source, target, or type
        
        Args:
            source: ID of the source node (optional)
            target: ID of the target node (optional)
            type: Type of relationship (optional)
            
        Returns:
            List of dictionaries with relationship information
        """
        relationships = []
        
        # Get all edges from the graph
        for s, t, data in self.graph.edges(data=True):
            # Apply filters
            if source is not None and s != source:
                continue
            if target is not None and t != target:
                continue
            if type is not None and data.get("type") != type:
                continue
            
            # Add to results
            relationships.append({
                "source": s,
                "target": t,
                **data
            })
        
        return relationships
    
    def search_nodes(self, query: str, node_type: str = None) -> List[Dict[str, Any]]:
        """Search for nodes by name or properties
        
        Args:
            query: Search query string
            node_type: Filter by node type (optional)
            
        Returns:
            List of matching nodes
        """
        results = []
        query = query.lower()
        
        for node_id, data in self.graph.nodes(data=True):
            # Check if node matches the query
            name_match = query in data.get("name", "").lower()
            id_match = query in node_id.lower()
            
            # Apply type filter
            type_match = True
            if node_type is not None:
                type_match = data.get("type") == node_type
            
            if (name_match or id_match) and type_match:
                results.append(dict(data))
        
        return results
    
    def visualize(self, output_file: str = "knowledge_graph.png", node_types: List[str] = None) -> str:
        """Visualize the knowledge graph and save to a file
        
        Args:
            output_file: Path to save the visualization
            node_types: List of node types to include (optional)
            
        Returns:
            Path to the saved visualization file
        """
        # Create a subgraph if node_types is specified
        if node_types is not None:
            nodes = [n for n, data in self.graph.nodes(data=True) if data.get("type") in node_types]
            graph = self.graph.subgraph(nodes)
        else:
            graph = self.graph
        
        # Create the visualization
        plt.figure(figsize=(12, 10))
        
        # Define node colors based on type
        node_colors = []
        for node in graph.nodes():
            node_type = graph.nodes[node].get("type")
            if node_type == "domain":
                node_colors.append("lightblue")
            elif node_type == "concept":
                node_colors.append("lightgreen")
            elif node_type == "law":
                node_colors.append("orange")
            elif node_type == "particle":
                node_colors.append("red")
            else:
                node_colors.append("gray")
        
        # Define edge colors based on type
        edge_colors = []
        for _, _, data in graph.edges(data=True):
            rel_type = data.get("type")
            if rel_type == "INCLUDES":
                edge_colors.append("blue")
            elif rel_type == "INSTANCE_OF":
                edge_colors.append("green")
            elif rel_type == "CAUSES":
                edge_colors.append("red")
            else:
                edge_colors.append("gray")
        
        # Draw the graph
        pos = nx.spring_layout(graph, seed=42)  # Consistent layout
        nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=500, alpha=0.8)
        nx.draw_networkx_edges(graph, pos, edge_color=edge_colors, width=1.5, alpha=0.7, arrows=True)
        nx.draw_networkx_labels(graph, pos, labels={n: graph.nodes[n].get("name", n) for n in graph.nodes()})
        
        # Save the visualization
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close()
        
        print(f"Knowledge graph visualization saved to {output_file}")
        return output_file
    
    def export_to_json(self, output_file: str) -> str:
        """Export the knowledge graph to a JSON file
        
        Args:
            output_file: Path to save the JSON file
            
        Returns:
            Path to the saved JSON file
        """
        # Convert NetworkX graph to a serializable format
        graph_data = {
            "nodes": [],
            "relationships": []
        }
        
        # Add nodes
        for node_id, data in self.graph.nodes(data=True):
            graph_data["nodes"].append({
                "id": node_id,
                **data
            })
        
        # Add relationships
        for source, target, data in self.graph.edges(data=True):
            graph_data["relationships"].append({
                "source": source,
                "target": target,
                **data
            })
        
        # Save to file
        with open(output_file, "w") as f:
            json.dump(graph_data, f, indent=2)
        
        print(f"Knowledge graph exported to {output_file}")
        return output_file
    
    def import_from_json(self, input_file: str) -> Dict[str, int]:
        """Import a knowledge graph from a JSON file
        
        Args:
            input_file: Path to the JSON file
            
        Returns:
            Dictionary with counts of imported nodes and relationships
        """
        try:
            with open(input_file, "r") as f:
                graph_data = json.load(f)
            
            # Clear existing graph
            self.graph.clear()
            
            # Add nodes
            for node_data in graph_data.get("nodes", []):
                node_id = node_data.pop("id")
                self.graph.add_node(node_id, **node_data)
            
            # Add relationships
            for rel_data in graph_data.get("relationships", []):
                source = rel_data.pop("source")
                target = rel_data.pop("target")
                self.graph.add_edge(source, target, **rel_data)
            
            # Update Neo4j if enabled
            if self.use_neo4j:
                self._neo4j_clear_database()
                for node_id, data in self.graph.nodes(data=True):
                    self._neo4j_add_node(node_id, data)
                for source, target, data in self.graph.edges(data=True):
                    self._neo4j_add_relationship(source, target, data.get("type", "RELATED_TO"), data)
            
            return {
                "nodes": self.graph.number_of_nodes(),
                "relationships": self.graph.number_of_edges()
            }
            
        except Exception as e:
            print(f"Error importing knowledge graph: {str(e)}")
            return {"error": str(e)}
    
    # Neo4j integration methods
    def _neo4j_add_node(self, node_id: str, properties: Dict[str, Any]) -> None:
        """Add a node to the Neo4j database
        
        Args:
            node_id: ID of the node
            properties: Node properties
        """
        if not self.use_neo4j or self.neo4j_driver is None:
            return
        
        # Extract node type for label
        node_type = properties.get("type", "Unknown")
        label = node_type.capitalize()
        
        # Create Cypher query
        query = f"""
        MERGE (n:{label} {{id: $id}})
        SET n += $properties
        RETURN n
        """
        
        # Execute query
        try:
            with self.neo4j_driver.session() as session:
                session.run(query, id=node_id, properties=properties)
        except Exception as e:
            print(f"Error adding node to Neo4j: {str(e)}")
    
    def _neo4j_add_relationship(self, source_id: str, target_id: str, rel_type: str, properties: Dict[str, Any]) -> None:
        """Add a relationship to the Neo4j database
        
        Args:
            source_id: ID of the source node
            target_id: ID of the target node
            rel_type: Type of relationship
            properties: Relationship properties
        """
        if not self.use_neo4j or self.neo4j_driver is None:
            return
        
        # Create Cypher query
        query = f"""
        MATCH (a {{id: $source_id}}), (b {{id: $target_id}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r += $properties
        RETURN r
        """
        
        # Execute query
        try:
            with self.neo4j_driver.session() as session:
                session.run(query, source_id=source_id, target_id=target_id, properties=properties)
        except Exception as e:
            print(f"Error adding relationship to Neo4j: {str(e)}")
    
    def _neo4j_clear_database(self) -> None:
        """Clear all data from the Neo4j database"""
        if not self.use_neo4j or self.neo4j_driver is None:
            return
        
        # Create Cypher query
        query = """
        MATCH (n)
        DETACH DELETE n
        """
        
        # Execute query
        try:
            with self.neo4j_driver.session() as session:
                session.run(query)
        except Exception as e:
            print(f"Error clearing Neo4j database: {str(e)}")
    
    def close(self) -> None:
        """Close the Neo4j connection"""
        if self.use_neo4j and self.neo4j_driver is not None:
            self.neo4j_driver.close()
            print("Neo4j connection closed.")