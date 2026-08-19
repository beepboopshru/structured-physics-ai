# Vector Search Module
# Implements semantic search for physics concepts using vector embeddings

import os
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union

# Try to import vector database clients if available
try:
    import weaviate
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False
    print("Warning: Weaviate client not available. Vector search features will be limited.")

class VectorSearchManager:
    """Class for managing vector-based semantic search of physics concepts"""
    
    def __init__(self, use_weaviate: bool = False, weaviate_url: str = None, weaviate_api_key: str = None):
        self.embeddings = {}
        self.documents = {}
        
        # Weaviate connection settings
        self.use_weaviate = use_weaviate and WEAVIATE_AVAILABLE
        self.weaviate_client = None
        
        if self.use_weaviate:
            if not weaviate_url:
                print("Warning: Weaviate URL not provided. Using in-memory vector search only.")
                self.use_weaviate = False
            else:
                try:
                    auth_config = weaviate.auth.AuthApiKey(api_key=weaviate_api_key) if weaviate_api_key else None
                    self.weaviate_client = weaviate.Client(url=weaviate_url, auth_client_secret=auth_config)
                    print("Connected to Weaviate vector database.")
                    self._initialize_weaviate_schema()
                except Exception as e:
                    print(f"Error connecting to Weaviate: {str(e)}")
                    self.use_weaviate = False
        
        print("Vector Search Manager initialized.")
    
    def _initialize_weaviate_schema(self) -> None:
        """Initialize the Weaviate schema for physics concepts"""
        if not self.use_weaviate or self.weaviate_client is None:
            return
        
        # Define schema for physics concepts
        schema = {
            "classes": [
                {
                    "class": "PhysicsConcept",
                    "description": "A physics concept, theory, or entity",
                    "properties": [
                        {
                            "name": "name",
                            "dataType": ["string"],
                            "description": "The name of the concept"
                        },
                        {
                            "name": "description",
                            "dataType": ["text"],
                            "description": "Detailed description of the concept"
                        },
                        {
                            "name": "domain",
                            "dataType": ["string"],
                            "description": "The physics domain this concept belongs to"
                        },
                        {
                            "name": "tags",
                            "dataType": ["string[]"]
                        }
                    ]
                },
                {
                    "class": "PhysicsEquation",
                    "description": "A mathematical equation in physics",
                    "properties": [
                        {
                            "name": "name",
                            "dataType": ["string"],
                            "description": "The name of the equation"
                        },
                        {
                            "name": "latex",
                            "dataType": ["string"],
                            "description": "LaTeX representation of the equation"
                        },
                        {
                            "name": "description",
                            "dataType": ["text"],
                            "description": "Explanation of the equation"
                        },
                        {
                            "name": "domain",
                            "dataType": ["string"],
                            "description": "The physics domain this equation belongs to"
                        }
                    ]
                }
            ]
        }
        
        # Create schema in Weaviate
        try:
            self.weaviate_client.schema.create(schema)
            print("Weaviate schema initialized for physics concepts.")
        except Exception as e:
            print(f"Error creating Weaviate schema: {str(e)}")
    
    def add_document(self, doc_id: str, text: str, metadata: Dict[str, Any] = None, embedding: List[float] = None) -> Dict[str, Any]:
        """Add a document to the vector search index
        
        Args:
            doc_id: Unique identifier for the document
            text: Text content of the document
            metadata: Additional metadata for the document
            embedding: Pre-computed embedding vector (optional)
            
        Returns:
            Dictionary with the document's information
        """
        if metadata is None:
            metadata = {}
        
        # Store document text and metadata
        self.documents[doc_id] = {
            "text": text,
            "metadata": metadata
        }
        
        # Generate or store embedding
        if embedding is None:
            # In a real implementation, we would use a model to generate the embedding
            # For now, we'll use a random vector as a placeholder
            embedding = np.random.rand(768).tolist()  # Typical embedding dimension
            print("Warning: Using random vector as placeholder. In production, use a proper embedding model.")
        
        self.embeddings[doc_id] = embedding
        
        # Add to Weaviate if enabled
        if self.use_weaviate and self.weaviate_client is not None:
            self._weaviate_add_document(doc_id, text, metadata, embedding)
        
        return {
            "doc_id": doc_id,
            "text_length": len(text),
            "metadata": metadata
        }
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for documents similar to the query
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of dictionaries with search results
        """
        # If using Weaviate, delegate to it
        if self.use_weaviate and self.weaviate_client is not None:
            return self._weaviate_search(query, top_k)
        
        # For in-memory search, we need to generate a query embedding
        # In a real implementation, we would use the same model as for document embeddings
        # For now, we'll use a simple placeholder approach
        
        # Generate a random query vector (placeholder)
        query_embedding = np.random.rand(768).tolist()
        print("Warning: Using random vector as placeholder. In production, use a proper embedding model.")
        
        # Compute similarities (dot product) with all document embeddings
        similarities = {}
        for doc_id, embedding in self.embeddings.items():
            similarity = np.dot(query_embedding, embedding)
            similarities[doc_id] = similarity
        
        # Sort by similarity and get top_k results
        top_results = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Format results
        results = []
        for doc_id, score in top_results:
            results.append({
                "doc_id": doc_id,
                "score": float(score),  # Convert numpy float to Python float
                "text": self.documents[doc_id]["text"],
                "metadata": self.documents[doc_id]["metadata"]
            })
        
        return results
    
    def _weaviate_add_document(self, doc_id: str, text: str, metadata: Dict[str, Any], embedding: List[float]) -> None:
        """Add a document to Weaviate
        
        Args:
            doc_id: Unique identifier for the document
            text: Text content of the document
            metadata: Additional metadata for the document
            embedding: Embedding vector
        """
        try:
            # Determine the class based on metadata
            class_name = "PhysicsEquation" if "latex" in metadata else "PhysicsConcept"
            
            # Prepare properties
            properties = {
                "name": metadata.get("name", doc_id),
                "description": text
            }
            
            # Add class-specific properties
            if class_name == "PhysicsEquation" and "latex" in metadata:
                properties["latex"] = metadata["latex"]
            
            if "domain" in metadata:
                properties["domain"] = metadata["domain"]
            
            if "tags" in metadata and isinstance(metadata["tags"], list):
                properties["tags"] = metadata["tags"]
            
            # Add to Weaviate with the vector
            self.weaviate_client.data_object.create(
                class_name=class_name,
                data_object=properties,
                uuid=doc_id,
                vector=embedding
            )
            
        except Exception as e:
            print(f"Error adding document to Weaviate: {str(e)}")
    
    def _weaviate_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for documents in Weaviate
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of dictionaries with search results
        """
        try:
            # In a real implementation, we would generate a query embedding using the same model
            # For now, we'll use Weaviate's built-in text search
            
            # Search in both classes
            concept_results = self.weaviate_client.query.get(
                "PhysicsConcept", ["name", "description", "domain", "tags"]
            ).with_bm25(
                query=query
            ).with_limit(top_k).do()
            
            equation_results = self.weaviate_client.query.get(
                "PhysicsEquation", ["name", "latex", "description", "domain"]
            ).with_bm25(
                query=query
            ).with_limit(top_k).do()
            
            # Combine and format results
            results = []
            
            # Process concept results
            if "data" in concept_results and "PhysicsConcept" in concept_results["data"]:
                for item in concept_results["data"]["PhysicsConcept"]:
                    results.append({
                        "doc_id": item.get("id", ""),
                        "score": item.get("_additional", {}).get("score", 0.0),
                        "text": item.get("description", ""),
                        "metadata": {
                            "name": item.get("name", ""),
                            "domain": item.get("domain", ""),
                            "tags": item.get("tags", []),
                            "type": "concept"
                        }
                    })
            
            # Process equation results
            if "data" in equation_results and "PhysicsEquation" in equation_results["data"]:
                for item in equation_results["data"]["PhysicsEquation"]:
                    results.append({
                        "doc_id": item.get("id", ""),
                        "score": item.get("_additional", {}).get("score", 0.0),
                        "text": item.get("description", ""),
                        "metadata": {
                            "name": item.get("name", ""),
                            "latex": item.get("latex", ""),
                            "domain": item.get("domain", ""),
                            "type": "equation"
                        }
                    })
            
            # Sort by score
            results.sort(key=lambda x: x["score"], reverse=True)
            
            # Limit to top_k
            return results[:top_k]
            
        except Exception as e:
            print(f"Error searching in Weaviate: {str(e)}")
            return []
    
    def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """Delete a document from the vector search index
        
        Args:
            doc_id: ID of the document to delete
            
        Returns:
            Dictionary with deletion status
        """
        # Remove from in-memory storage
        if doc_id in self.documents:
            del self.documents[doc_id]
        
        if doc_id in self.embeddings:
            del self.embeddings[doc_id]
        
        # Remove from Weaviate if enabled
        if self.use_weaviate and self.weaviate_client is not None:
            try:
                # Try to delete from both classes
                self.weaviate_client.data_object.delete(uuid=doc_id, class_name="PhysicsConcept")
                self.weaviate_client.data_object.delete(uuid=doc_id, class_name="PhysicsEquation")
            except Exception as e:
                print(f"Error deleting document from Weaviate: {str(e)}")
        
        return {"status": "success", "message": f"Document {doc_id} deleted"}
    
    def close(self) -> None:
        """Close connections to external services"""
        # Nothing to do for in-memory storage
        # Weaviate client doesn't need explicit closing