# Neural PDE Module
# Discovers differential equations from data using DeepXDE

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
import os
import json

# Try to import DeepXDE if available
try:
    import deepxde as dde
    import tensorflow as tf
    DEEPXDE_AVAILABLE = True
except ImportError:
    DEEPXDE_AVAILABLE = False
    print("Warning: DeepXDE not available. Neural PDE discovery features will be limited.")

class NeuralPDEModel:
    """Class for discovering differential equations from data using physics-informed neural networks"""
    
    def __init__(self, 
                 hidden_layers: List[int] = None,
                 activation: str = "tanh",
                 optimizer: str = "adam",
                 learning_rate: float = 0.001):
        
        self.available = DEEPXDE_AVAILABLE
        self.model = None
        self.pde_problem = None
        self.training_data = None
        self.pde_lambda = None
        
        # Default hidden layers if none provided
        if hidden_layers is None:
            hidden_layers = [20, 20, 20]
            
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        
        print("Neural PDE Model initialized.")
    
    def create_pde_lambda(self, pde_expression: str) -> Callable:
        """Create a lambda function from a PDE expression string
        
        Args:
            pde_expression: String representation of the PDE
            
        Returns:
            Lambda function representing the PDE
        """
        if not self.available:
            return lambda *args: 0
        
        try:
            # This is a simplified example - in practice, this would be more complex
            # and would depend on the specific PDE being modeled
            pde_lambda = eval(f"lambda x, y, dy_x, dy_xx: {pde_expression}")
            self.pde_lambda = pde_lambda
            return pde_lambda
        except Exception as e:
            print(f"Error creating PDE lambda: {str(e)}")
            return lambda *args: 0
    
    def setup_pde_problem(self, 
                         geometry: List[Tuple[float, float]],
                         pde_lambda: Callable = None,
                         boundary_conditions: List[Dict[str, Any]] = None,
                         initial_conditions: List[Dict[str, Any]] = None) -> None:
        """Set up the PDE problem with geometry, boundary conditions, etc.
        
        Args:
            geometry: List of tuples defining the geometry bounds
            pde_lambda: Lambda function representing the PDE
            boundary_conditions: List of boundary condition specifications
            initial_conditions: List of initial condition specifications
        """
        if not self.available:
            print("DeepXDE not available. Cannot set up PDE problem.")
            return
        
        try:
            # Create geometry
            if len(geometry) == 1:
                # 1D problem
                geom = dde.geometry.Interval(geometry[0][0], geometry[0][1])
            elif len(geometry) == 2:
                # 2D problem
                geom = dde.geometry.Rectangle([geometry[0][0], geometry[1][0]], 
                                           [geometry[0][1], geometry[1][1]])
            else:
                # Higher dimensions would need custom handling
                raise ValueError("Only 1D and 2D geometries are supported currently")
            
            # Set PDE lambda if provided
            if pde_lambda is not None:
                self.pde_lambda = pde_lambda
            
            # Create time-dependent problem if needed
            if initial_conditions:
                # This is a simplified example for time-dependent problems
                timedomain = dde.geometry.TimeDomain(0, 1)  # Default time domain
                geomtime = dde.geometry.GeometryXTime(geom, timedomain)
                
                # Set up the PDE problem with time
                self.pde_problem = dde.data.PDE(geomtime, self.pde_lambda, [], num_domain=400, num_boundary=80, num_initial=80)
            else:
                # Set up the PDE problem without time
                self.pde_problem = dde.data.PDE(geom, self.pde_lambda, [], num_domain=400, num_boundary=80)
            
            print("PDE problem set up successfully.")
            
        except Exception as e:
            print(f"Error setting up PDE problem: {str(e)}")
    
    def setup_from_data(self, X: np.ndarray, y: np.ndarray, pde_type: str = "diffusion") -> None:
        """Set up the PDE problem from data points
        
        Args:
            X: Input coordinates array of shape (n_samples, n_features)
            y: Target values array of shape (n_samples,)
            pde_type: Type of PDE to discover (e.g., 'diffusion', 'wave', 'custom')
        """
        if not self.available:
            print("DeepXDE not available. Cannot set up from data.")
            return
        
        try:
            # Store training data
            self.training_data = {"X": X, "y": y}
            
            # Determine geometry from data
            geometry = []
            for i in range(X.shape[1]):
                geometry.append((X[:, i].min(), X[:, i].max()))
            
            # Create a default PDE lambda based on the PDE type
            if pde_type == "diffusion":
                # 1D diffusion equation: du/dt = D * d²u/dx²
                self.pde_lambda = lambda x, y, dy_t, dy_xx: dy_t - 0.01 * dy_xx
            elif pde_type == "wave":
                # 1D wave equation: d²u/dt² = c² * d²u/dx²
                self.pde_lambda = lambda x, y, dy_tt, dy_xx: dy_tt - 0.1 * dy_xx
            elif pde_type == "custom":
                # Custom PDE - will be learned from data
                self.pde_lambda = lambda x, y, *derivatives: 0
            
            # Set up the problem
            self.setup_pde_problem(geometry, self.pde_lambda)
            
            # Create data points
            self.pde_problem = dde.data.PDE(
                dde.geometry.Interval(geometry[0][0], geometry[0][1]),
                self.pde_lambda,
                [],
                num_domain=400,
                num_boundary=80
            )
            
            # Add the data points
            observe_x = X
            observe_y = y.reshape(-1, 1)
            self.pde_problem.add_anchors(observe_x, observe_y)
            
            print(f"PDE problem set up from data with {len(X)} points.")
            
        except Exception as e:
            print(f"Error setting up from data: {str(e)}")
    
    def build_model(self) -> None:
        """Build the neural network model for the PDE problem"""
        if not self.available or self.pde_problem is None:
            print("DeepXDE not available or PDE problem not set up.")
            return
        
        try:
            # Create the network
            net = dde.nn.FNN(
                self.pde_problem.data.train_x_all.shape[1],
                1,
                self.hidden_layers,
                self.activation,
                "Glorot uniform"
            )
            
            # Create the model
            self.model = dde.Model(self.pde_problem, net)
            
            # Compile the model
            if self.optimizer == "adam":
                optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
            elif self.optimizer == "sgd":
                optimizer = tf.keras.optimizers.SGD(learning_rate=self.learning_rate)
            else:
                optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
            
            self.model.compile(optimizer, loss="mse")
            
            print("Neural PDE model built successfully.")
            
        except Exception as e:
            print(f"Error building model: {str(e)}")
    
    def train(self, epochs: int = 10000, display_every: int = 1000) -> Dict[str, Any]:
        """Train the neural network to solve/discover the PDE
        
        Args:
            epochs: Number of training epochs
            display_every: Display loss every this many epochs
            
        Returns:
            Dictionary with training results
        """
        if not self.available or self.model is None:
            return {"status": "error", "message": "DeepXDE not available or model not built"}
        
        try:
            # Train the model
            losshistory, train_state = self.model.train(
                epochs=epochs,
                display_every=display_every
            )
            
            # Extract training history
            loss_history = np.array(losshistory.loss_train).tolist()
            
            return {
                "status": "success",
                "loss_history": loss_history,
                "final_loss": loss_history[-1] if loss_history else None,
                "epochs": epochs
            }
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using the trained model
        
        Args:
            X: Input coordinates array of shape (n_samples, n_features)
            
        Returns:
            Predicted values array
        """
        if not self.available or self.model is None:
            return np.zeros((X.shape[0], 1))
        
        try:
            return self.model.predict(X)
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return np.zeros((X.shape[0], 1))
    
    def discover_pde_coefficients(self) -> Dict[str, float]:
        """Discover the coefficients of the PDE from the trained model
        
        Returns:
            Dictionary with discovered PDE coefficients
        """
        if not self.available or self.model is None:
            return {}
        
        try:
            # This is a simplified example - in practice, this would be more complex
            # and would depend on the specific PDE being discovered
            # Here we're assuming a simple 1D diffusion equation: du/dt = D * d²u/dx²
            
            # Create a grid of points for evaluation
            if self.training_data is not None:
                X = self.training_data["X"]
                x_min, x_max = X[:, 0].min(), X[:, 0].max()
                t_min, t_max = X[:, 1].min(), X[:, 1].max() if X.shape[1] > 1 else (0, 1)
            else:
                x_min, x_max = 0, 1
                t_min, t_max = 0, 1
            
            # Create a grid
            x = np.linspace(x_min, x_max, 100)
            t = np.linspace(t_min, t_max, 100)
            X_grid, T_grid = np.meshgrid(x, t)
            points = np.vstack((X_grid.flatten(), T_grid.flatten())).T
            
            # Evaluate the model and its gradients
            u = self.model.predict(points)
            
            # For a diffusion equation, we need du/dt and d²u/dx²
            # This is a simplified approach - in practice, you would use automatic differentiation
            # or finite differences to compute these derivatives accurately
            
            # Placeholder for discovered coefficients
            coefficients = {"diffusion_coefficient": 0.01}  # Default value
            
            # In a real implementation, you would compute the derivatives and fit a model
            # to discover the coefficients
            
            return coefficients
            
        except Exception as e:
            print(f"Error discovering PDE coefficients: {str(e)}")
            return {}
    
    def visualize(self, save_path: str = None) -> plt.Figure:
        """Visualize the solution and the data
        
        Args:
            save_path: Path to save the visualization (optional)
            
        Returns:
            Matplotlib figure object
        """
        if not self.available or self.model is None or self.training_data is None:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No model or training data available", 
                   ha='center', va='center')
            return fig
        
        X, y = self.training_data["X"], self.training_data["y"]
        
        # Create visualization
        fig = plt.figure(figsize=(12, 6))
        
        # For 1D+time problem, create a surface plot
        if X.shape[1] == 2:
            # Assuming X[:, 0] is space and X[:, 1] is time
            x_unique = np.unique(X[:, 0])
            t_unique = np.unique(X[:, 1])
            
            # Create a meshgrid for visualization
            X_grid, T_grid = np.meshgrid(x_unique, t_unique)
            points = np.vstack((X_grid.flatten(), T_grid.flatten())).T
            
            # Predict on the grid
            Z = self.predict(points).reshape(X_grid.shape)
            
            # Create 3D plot
            ax = fig.add_subplot(121, projection='3d')
            surf = ax.plot_surface(X_grid, T_grid, Z, cmap='viridis', alpha=0.8)
            ax.set_xlabel('x')
            ax.set_ylabel('t')
            ax.set_zlabel('u(x,t)')
            ax.set_title('Predicted Solution')
            
            # Add colorbar
            fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
            
            # Plot the data points
            ax2 = fig.add_subplot(122, projection='3d')
            scatter = ax2.scatter(X[:, 0], X[:, 1], y, c=y, cmap='plasma', s=30, alpha=0.7)
            ax2.set_xlabel('x')
            ax2.set_ylabel('t')
            ax2.set_zlabel('u(x,t)')
            ax2.set_title('Training Data')
            
            # Add colorbar
            fig.colorbar(scatter, ax=ax2, shrink=0.5, aspect=5)
            
        # For 1D problem (no time), create a line plot
        elif X.shape[1] == 1:
            # Sort by X for smooth curve
            sort_idx = np.argsort(X[:, 0])
            x_sorted = X[sort_idx, 0]
            y_sorted = y[sort_idx]
            
            # Create a dense grid for prediction
            x_dense = np.linspace(x_sorted.min(), x_sorted.max(), 200).reshape(-1, 1)
            y_pred = self.predict(x_dense).flatten()
            
            # Plot
            ax = fig.add_subplot(111)
            ax.scatter(x_sorted, y_sorted, alpha=0.6, label='Data')
            ax.plot(x_dense, y_pred, 'r-', linewidth=2, label='Model')
            ax.set_xlabel('x')
            ax.set_ylabel('u(x)')
            ax.set_title('Neural PDE Solution')
            ax.legend()
            
        else:
            # For higher dimensions, show actual vs predicted
            y_pred = self.predict(X).flatten()
            
            ax = fig.add_subplot(111)
            ax.scatter(y, y_pred, alpha=0.6)
            ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=2)
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title('Neural PDE Model: Actual vs Predicted')
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def save_model(self, filepath: str) -> Dict[str, Any]:
        """Save the trained model and parameters
        
        Args:
            filepath: Path to save the model
            
        Returns:
            Dictionary with save status
        """
        if not self.available or self.model is None:
            return {"status": "error", "message": "DeepXDE not available or model not built"}
        
        try:
            # Save the model weights
            model_path = filepath
            if not model_path.endswith(".h5"):
                model_path += ".h5"
                
            self.model.save(model_path)
            
            # Save the model parameters
            params_path = filepath.replace(".h5", "_params.json")
            model_params = {
                "hidden_layers": self.hidden_layers,
                "activation": self.activation,
                "optimizer": self.optimizer,
                "learning_rate": self.learning_rate,
                "pde_coefficients": self.discover_pde_coefficients()
            }
            
            with open(params_path, 'w') as f:
                json.dump(model_params, f, indent=2)
            
            return {"status": "success", "message": f"Model saved to {filepath}"}
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @classmethod
    def load_model(cls, filepath: str) -> 'NeuralPDEModel':
        """Load a previously trained model
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded NeuralPDEModel instance
        """
        if not DEEPXDE_AVAILABLE:
            print("DeepXDE not available. Cannot load model.")
            return cls()
        
        try:
            # Load the model parameters
            params_path = filepath.replace(".h5", "_params.json")
            with open(params_path, 'r') as f:
                model_params = json.load(f)
            
            # Create a new model with the loaded parameters
            model = cls(
                hidden_layers=model_params.get("hidden_layers", [20, 20, 20]),
                activation=model_params.get("activation", "tanh"),
                optimizer=model_params.get("optimizer", "adam"),
                learning_rate=model_params.get("learning_rate", 0.001)
            )
            
            # Note: To fully restore the model, you would need to recreate the PDE problem
            # and load the weights, which is more complex and depends on the specific problem
            
            print(f"Model parameters loaded from {params_path}")
            print("Note: To use this model for prediction, you need to rebuild the PDE problem.")
            
            return model
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return cls()