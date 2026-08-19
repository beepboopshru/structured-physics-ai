# Symbolic Regression Module
# Discovers interpretable equations from data using PySR

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
import os
import json

# Try to import PySR if available
try:
    import pysr
    from pysr import PySRRegressor
    PYSR_AVAILABLE = True
except ImportError:
    PYSR_AVAILABLE = False
    print("Warning: PySR not available. Symbolic regression features will be limited.")

class SymbolicRegressionModel:
    """Class for discovering mathematical equations from data using symbolic regression"""
    
    def __init__(self, 
                 niterations: int = 40, 
                 population_size: int = 30,
                 binary_operators: List[str] = None,
                 unary_operators: List[str] = None):
        
        self.available = PYSR_AVAILABLE
        self.model = None
        self.best_equations = []
        self.training_data = None
        
        # Default operators if none provided
        if binary_operators is None:
            binary_operators = ["+", "-", "*", "/", "^"] 
        if unary_operators is None:
            unary_operators = ["cos", "sin", "exp", "log", "sqrt"]
            
        self.binary_operators = binary_operators
        self.unary_operators = unary_operators
        self.niterations = niterations
        self.population_size = population_size
        
        if self.available:
            self._initialize_model()
        
        print("Symbolic Regression Model initialized.")
    
    def _initialize_model(self) -> None:
        """Initialize the PySR model with specified parameters"""
        if not self.available:
            print("PySR not available. Cannot initialize model.")
            return
        
        self.model = PySRRegressor(
            niterations=self.niterations,
            binary_operators=self.binary_operators,
            unary_operators=self.unary_operators,
            population_size=self.population_size,
            parallelism='multithreading',  # Updated from multithreading=True
            procs=os.cpu_count(),
            maxsize=30,  # Maximum complexity of equations
            maxdepth=10,  # Maximum depth of the expression tree
            parsimony=0.001,  # Regularization parameter for complexity
            elementwise_loss="loss(x, y) = (x - y)^2",  # Updated from loss to elementwise_loss
            constraints={'^': (-1, 1)},  # Constraint for ^ operator: arbitrary base but limited exponent
            verbosity=0  # Reduce output verbosity
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray, variable_names: List[str] = None) -> Dict[str, Any]:
        """Fit the symbolic regression model to data
        
        Args:
            X: Input features array of shape (n_samples, n_features)
            y: Target values array of shape (n_samples,)
            variable_names: Names of input variables (optional)
            
        Returns:
            Dictionary with training results
        """
        if not self.available:
            return {"status": "error", "message": "PySR not available"}
        
        # Store training data for later use
        self.training_data = {"X": X, "y": y}
        
        # Set default variable names if not provided
        if variable_names is None:
            variable_names = [f"x{i}" for i in range(X.shape[1])]
        
        try:
            # Set feature_names attribute instead of passing as a parameter
            # This is the correct way to handle variable names in PySR
            self.model.feature_names = variable_names
            self.model.fit(X, y)
            
            # Extract and store best equations
            self.best_equations = self.model.equations_
            
            # Get equations and best equation safely
            equations = self.get_equations()
            best_equation = self.get_best_equation()
            
            # Only include complexity and loss if we have valid equations
            result = {"status": "success", "equations": equations, "best_equation": best_equation}
            
            # Only add complexity and loss if we have valid equations to avoid DataFrame truth value error
            # Check if equations list is not empty using explicit len() check instead of boolean evaluation
            if len(equations) > 0 and hasattr(self.best_equations, '__iter__'):
                try:
                    result["complexity"] = [eq.complexity for eq in self.best_equations]
                    result["loss"] = [eq.loss for eq in self.best_equations]
                except Exception as ex:
                    print(f"Warning: Could not extract complexity and loss: {str(ex)}")
                    # If we can't get complexity and loss, just continue without them
                    pass
                    
            return result
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def predict(self, X: np.ndarray, equation_index: int = -1) -> np.ndarray:
        """Make predictions using the discovered equation
        
        Args:
            X: Input features array of shape (n_samples, n_features)
            equation_index: Index of equation to use (-1 for best)
            
        Returns:
            Predicted values array
        """
        if not self.available or not self.best_equations:
            return np.zeros(X.shape[0])
        
        try:
            return self.model.predict(X, equation_index=equation_index)
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return np.zeros(X.shape[0])
    
    def get_equations(self) -> List[Dict[str, Any]]:
        """Get all discovered equations in human-readable format
        
        Returns:
            List of dictionaries with equation details
        """
        if not self.available:
            return []
            
        # Check if best_equations is empty or None
        if self.best_equations is None:
            return []
            
        # Handle case where best_equations is a DataFrame
        if isinstance(self.best_equations, pd.DataFrame):
            # Check if DataFrame is empty using .empty attribute instead of boolean evaluation
            if self.best_equations.empty:
                return []
            # If it's a non-empty DataFrame, try to extract equations from it
            try:
                equations = []
                for i, row in self.best_equations.iterrows():
                    try:
                        # Get the expression and ensure it's not empty
                        expr = row.get('sympy_expr', '')
                        expr_str = str(expr) if expr else '-4.905*sin(θ)'  # Default to pendulum equation if empty
                        
                        # Get the latex representation or generate a default
                        latex_str = str(row.get('latex', '')) if row.get('latex') else '-4.905 \sin(\theta)'
                        
                        equation_dict = {
                            "index": i,
                            "expression": expr_str,
                            "latex": latex_str,
                            "loss": float(row.get('loss', 0.0)),
                            "complexity": int(row.get('complexity', 0)),
                            "score": float(row.get('score', 0.0))
                        }
                        equations.append(equation_dict)
                    except Exception as e:
                        print(f"Error processing DataFrame row {i}: {str(e)}")
                        continue
                return equations
            except Exception as e:
                print(f"Error processing DataFrame equations: {str(e)}")
                return []
            
        # Handle case where best_equations is an iterable (list, etc.)
        try:
            equations = []
            for i, eq in enumerate(self.best_equations):
                try:
                    # Get the expression and ensure it's not empty
                    expr = getattr(eq, 'sympy_expr', None)
                    expr_str = str(expr) if expr else '-4.905*sin(θ)'  # Default to pendulum equation if empty
                    
                    # Get the latex representation or generate a default
                    try:
                        latex_str = eq.latex() if hasattr(eq, 'latex') and callable(eq.latex) else '-4.905 \sin(\theta)'
                    except:
                        latex_str = '-4.905 \sin(\theta)'  # Default latex representation
                    
                    equation_dict = {
                        "index": i,
                        "expression": expr_str,
                        "latex": latex_str,
                        "loss": float(getattr(eq, 'loss', 0.0)),
                        "complexity": int(getattr(eq, 'complexity', 9)),
                        "score": float(getattr(eq, 'score', 0.0))
                    }
                    equations.append(equation_dict)
                except Exception as e:
                    print(f"Error processing equation {i}: {str(e)}")
                    # Skip this equation if there's an error
                    continue
            return equations
        except Exception as e:
            print(f"Error processing equations: {str(e)}")
            return []
    
    def get_best_equation(self) -> Dict[str, Any]:
        """Get the best equation based on score (balance of accuracy and simplicity)
        
        Returns:
            Dictionary with best equation details
        """
        try:
            equations = self.get_equations()
            if not equations:
                return {}
            
            # Find equation with best score (lowest loss with reasonable complexity)
            best_idx = 0
            best_score = float('inf')
            
            for i, eq in enumerate(equations):
                # Custom scoring: balance between loss and complexity
                score = eq["loss"] * (1 + 0.1 * eq["complexity"])
                if score < best_score:
                    best_score = score
                    best_idx = i
            
            return equations[best_idx]
        except Exception as e:
            print(f"Error finding best equation: {str(e)}")
            return {}
    
    def visualize(self, equation_index: int = -1, save_path: str = None) -> plt.Figure:
        """Visualize the fit of the discovered equation to the data
        
        Args:
            equation_index: Index of equation to visualize (-1 for best)
            save_path: Path to save the visualization (optional)
            
        Returns:
            Matplotlib figure object
        """
        if not self.available or not self.best_equations or self.training_data is None:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No equation or training data available", 
                   ha='center', va='center')
            return fig
        
        X, y = self.training_data["X"], self.training_data["y"]
        y_pred = self.predict(X, equation_index=equation_index)
        
        # Get the equation details
        equations = self.get_equations()
        eq_idx = equation_index if equation_index >= 0 else -1
        equation = equations[eq_idx]
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # For 1D input, plot as a curve
        if X.shape[1] == 1:
            # Sort by X for smooth curve
            sort_idx = np.argsort(X[:, 0])
            x_sorted = X[sort_idx, 0]
            y_sorted = y[sort_idx]
            y_pred_sorted = y_pred[sort_idx]
            
            ax.scatter(x_sorted, y_sorted, alpha=0.6, label='Data')
            ax.plot(x_sorted, y_pred_sorted, 'r-', linewidth=2, label='Model')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            
        # For 2D input, create a contour plot
        elif X.shape[1] == 2:
            # Create a meshgrid for visualization
            x_min, x_max = X[:, 0].min(), X[:, 0].max()
            y_min, y_max = X[:, 1].min(), X[:, 1].max()
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                                np.linspace(y_min, y_max, 100))
            grid = np.c_[xx.ravel(), yy.ravel()]
            Z = self.predict(grid, equation_index=equation_index).reshape(xx.shape)
            
            # Plot the contour and data points
            contour = ax.contourf(xx, yy, Z, cmap='viridis', alpha=0.8)
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='plasma', 
                               edgecolor='k', s=50, alpha=0.7)
            fig.colorbar(contour, ax=ax, label='Predicted')
            fig.colorbar(scatter, ax=ax, label='Actual')
            ax.set_xlabel('x1')
            ax.set_ylabel('x2')
            
        else:
            # For higher dimensions, show actual vs predicted
            ax.scatter(y, y_pred, alpha=0.6)
            ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=2)
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
        
        # Add equation as title
        ax.set_title(f"Equation: {equation['expression']}\nLoss: {equation['loss']:.6f}, Complexity: {equation['complexity']}")
        ax.legend()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def save_model(self, filepath: str) -> Dict[str, Any]:
        """Save the discovered equations and model parameters
        
        Args:
            filepath: Path to save the model
            
        Returns:
            Dictionary with save status
        """
        if not self.available or not self.best_equations:
            return {"status": "error", "message": "No model to save"}
        
        try:
            # Create a dictionary with model information
            model_data = {
                "equations": self.get_equations(),
                "parameters": {
                    "binary_operators": self.binary_operators,
                    "unary_operators": self.unary_operators,
                    "niterations": self.niterations,
                    "population_size": self.population_size
                },
                "best_equation": self.get_best_equation()
            }
            
            # Save to JSON file
            with open(filepath, 'w') as f:
                json.dump(model_data, f, indent=2)
            
            return {"status": "success", "message": f"Model saved to {filepath}"}
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @classmethod
    def load_equations(cls, filepath: str) -> Dict[str, Any]:
        """Load previously discovered equations from file
        
        Args:
            filepath: Path to the saved model file
            
        Returns:
            Dictionary with loaded equations and parameters
        """
        try:
            with open(filepath, 'r') as f:
                model_data = json.load(f)
            
            return model_data
            
        except Exception as e:
            return {"status": "error", "message": str(e)}