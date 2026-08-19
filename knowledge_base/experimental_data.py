# Experimental Data Manager Module
# Handles integration with experimental physics data sources

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union

class ExperimentalDataManager:
    """Class for managing experimental physics data from various sources"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.datasets = {}
        self.data_sources = {
            "cern": {
                "name": "CERN Open Data",
                "url": "http://opendata.cern.ch/",
                "description": "Open data from CERN experiments"
            },
            "nasa": {
                "name": "NASA Astrophysics Data System",
                "url": "https://ui.adsabs.harvard.edu/",
                "description": "Astrophysics data from NASA"
            },
            "nist": {
                "name": "NIST Atomic Spectra Database",
                "url": "https://www.nist.gov/pml/atomic-spectra-database",
                "description": "Atomic spectra data from NIST"
            }
        }
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        print("Experimental Data Manager initialized.")
    
    def list_available_sources(self) -> Dict[str, Dict[str, str]]:
        """List all available data sources
        
        Returns:
            Dictionary of data sources with their metadata
        """
        return self.data_sources
    
    def fetch_data(self, source: str, dataset_id: str, **kwargs) -> Dict[str, Any]:
        """Fetch data from a specific source
        
        Args:
            source: Data source identifier (e.g., 'cern', 'nasa', 'nist')
            dataset_id: Identifier for the specific dataset
            **kwargs: Additional parameters for the data fetch
            
        Returns:
            Dictionary containing the fetched data and its metadata
        """
        if source not in self.data_sources:
            return {"error": f"Data source '{source}' not found"}
        
        # Implementation will connect to actual data sources in future versions
        # For now, return a placeholder message
        return {
            "status": "planned",
            "source": source,
            "dataset_id": dataset_id,
            "message": f"Data fetching from {self.data_sources[source]['name']} is planned for future versions"
        }
    
    def load_local_dataset(self, name: str, file_path: str) -> Dict[str, Any]:
        """Load a dataset from a local file
        
        Args:
            name: Name to assign to the dataset
            file_path: Path to the data file
            
        Returns:
            Dictionary containing the loaded data and its metadata
        """
        try:
            # Determine file type from extension
            _, ext = os.path.splitext(file_path)
            
            if ext.lower() == '.csv':
                data = pd.read_csv(file_path)
            elif ext.lower() == '.json':
                with open(file_path, 'r') as f:
                    data = json.load(f)
            elif ext.lower() in ['.npy', '.npz']:
                data = np.load(file_path)
            else:
                return {"error": f"Unsupported file format: {ext}"}
            
            # Store the dataset
            self.datasets[name] = {
                "data": data,
                "source": "local",
                "file_path": file_path,
                "metadata": {
                    "rows": len(data) if hasattr(data, '__len__') else "unknown",
                    "format": ext[1:]
                }
            }
            
            print(f"Loaded dataset '{name}' from {file_path}")
            return {"status": "success", "name": name, "rows": self.datasets[name]["metadata"]["rows"]}
            
        except Exception as e:
            return {"error": f"Error loading dataset {name}: {str(e)}"}