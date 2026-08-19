# Symbolic Knowledge Module
# Handles formalized physics equations and symbolic mathematics

import sympy as sp
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union

class SymbolicKnowledgeManager:
    """Class for managing symbolic physics knowledge and equations"""
    
    def __init__(self):
        self.equations = {}
        self.symbols = {}
        self.constants = self._initialize_constants()
        print("Symbolic Knowledge Manager initialized.")
    
    def _initialize_constants(self) -> Dict[str, sp.Symbol]:
        """Initialize common physics constants as SymPy symbols with values
        
        Returns:
            Dictionary of physics constants
        """
        constants = {
            # Fundamental constants
            "c": sp.Symbol("c", real=True, positive=True),  # Speed of light
            "G": sp.Symbol("G", real=True, positive=True),  # Gravitational constant
            "h": sp.Symbol("h", real=True, positive=True),  # Planck constant
            "hbar": sp.Symbol("hbar", real=True, positive=True),  # Reduced Planck constant
            "e": sp.Symbol("e", real=True, positive=True),  # Elementary charge
            "epsilon_0": sp.Symbol("epsilon_0", real=True, positive=True),  # Vacuum permittivity
            "mu_0": sp.Symbol("mu_0", real=True, positive=True),  # Vacuum permeability
            "k_B": sp.Symbol("k_B", real=True, positive=True),  # Boltzmann constant
            
            # Particle masses
            "m_e": sp.Symbol("m_e", real=True, positive=True),  # Electron mass
            "m_p": sp.Symbol("m_p", real=True, positive=True),  # Proton mass
            "m_n": sp.Symbol("m_n", real=True, positive=True),  # Neutron mass
        }
        
        # Set numerical values for constants
        constants_values = {
            "c": 299792458,  # m/s
            "G": 6.67430e-11,  # m^3 kg^-1 s^-2
            "h": 6.62607015e-34,  # J s
            "hbar": 1.054571817e-34,  # J s
            "e": 1.602176634e-19,  # C
            "epsilon_0": 8.8541878128e-12,  # F/m
            "mu_0": 1.25663706212e-6,  # N/A^2
            "k_B": 1.380649e-23,  # J/K
            "m_e": 9.1093837015e-31,  # kg
            "m_p": 1.67262192369e-27,  # kg
            "m_n": 1.67492749804e-27,  # kg
        }
        
        # Create a dictionary to store constants with their values
        constants_with_values = {}
        for name, symbol in constants.items():
            value = constants_values.get(name)
            constants_with_values[name] = {
                "symbol": symbol,
                "value": value,
                "units": self._get_constant_unit(name)
            }
        
        return constants_with_values
    
    def _get_constant_unit(self, constant_name: str) -> str:
        """Get the SI unit for a physical constant
        
        Args:
            constant_name: Name of the constant
            
        Returns:
            String representation of the SI unit
        """
        units = {
            "c": "m/s",
            "G": "m^3 kg^-1 s^-2",
            "h": "J s",
            "hbar": "J s",
            "e": "C",
            "epsilon_0": "F/m",
            "mu_0": "N/A^2",
            "k_B": "J/K",
            "m_e": "kg",
            "m_p": "kg",
            "m_n": "kg",
        }
        return units.get(constant_name, "")
    
    def create_symbol(self, name: str, description: str = "", **kwargs) -> sp.Symbol:
        """Create a SymPy symbol and store it in the manager
        
        Args:
            name: Name of the symbol
            description: Description of what the symbol represents
            **kwargs: Additional properties for the symbol (e.g., real=True)
            
        Returns:
            The created SymPy symbol
        """
        symbol = sp.Symbol(name, **kwargs)
        self.symbols[name] = {
            "symbol": symbol,
            "description": description,
            "properties": kwargs
        }
        return symbol
    
    def get_symbol(self, name: str) -> Optional[sp.Symbol]:
        """Get a symbol by name
        
        Args:
            name: Name of the symbol
            
        Returns:
            The SymPy symbol if found, None otherwise
        """
        if name in self.symbols:
            return self.symbols[name]["symbol"]
        return None
    
    def get_constant(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a physical constant by name
        
        Args:
            name: Name of the constant
            
        Returns:
            Dictionary with the constant's symbol, value, and units if found, None otherwise
        """
        return self.constants.get(name)
    
    def add_equation(self, name: str, equation: sp.Expr, description: str = "", tags: List[str] = None) -> Dict[str, Any]:
        """Add a physics equation to the knowledge base
        
        Args:
            name: Name of the equation (e.g., "Newton's Second Law")
            equation: SymPy expression representing the equation
            description: Description of the equation
            tags: List of tags for categorizing the equation
            
        Returns:
            Dictionary with the added equation's information
        """
        if tags is None:
            tags = []
        
        self.equations[name] = {
            "equation": equation,
            "description": description,
            "tags": tags,
            "symbols": list(equation.free_symbols),
            "latex": sp.latex(equation)
        }
        
        return self.equations[name]
    
    def get_equation(self, name: str) -> Optional[Dict[str, Any]]:
        """Get an equation by name
        
        Args:
            name: Name of the equation
            
        Returns:
            Dictionary with the equation's information if found, None otherwise
        """
        return self.equations.get(name)
    
    def list_equations(self, tag: str = None) -> List[str]:
        """List all equations, optionally filtered by tag
        
        Args:
            tag: Tag to filter equations by
            
        Returns:
            List of equation names
        """
        if tag is None:
            return list(self.equations.keys())
        
        return [name for name, eq_data in self.equations.items() if tag in eq_data["tags"]]
    
    def solve_for_variable(self, equation_name: str, variable: str) -> Optional[sp.Expr]:
        """Solve an equation for a specific variable
        
        Args:
            equation_name: Name of the equation to solve
            variable: Name of the variable to solve for
            
        Returns:
            SymPy expression representing the solution if successful, None otherwise
        """
        if equation_name not in self.equations:
            return None
        
        equation = self.equations[equation_name]["equation"]
        var_symbol = self.get_symbol(variable)
        
        if var_symbol is None:
            # Try to find the variable in the equation's free symbols
            for sym in equation.free_symbols:
                if sym.name == variable:
                    var_symbol = sym
                    break
        
        if var_symbol is None:
            return None
        
        try:
            # Rearrange equation to standard form: expr = 0
            if isinstance(equation, sp.Equality):
                equation = equation.lhs - equation.rhs
            
            # Solve for the variable
            solution = sp.solve(equation, var_symbol)
            
            if solution:
                return solution[0]  # Return the first solution
            return None
        except Exception as e:
            print(f"Error solving equation: {str(e)}")
            return None
    
    def initialize_common_equations(self) -> None:
        """Initialize the knowledge base with common physics equations"""
        # Create common symbols
        m = self.create_symbol("m", "mass", real=True, positive=True)
        a = self.create_symbol("a", "acceleration", real=True)
        F = self.create_symbol("F", "force", real=True)
        v = self.create_symbol("v", "velocity", real=True)
        t = self.create_symbol("t", "time", real=True, positive=True)
        x = self.create_symbol("x", "position", real=True)
        E = self.create_symbol("E", "energy", real=True)
        p = self.create_symbol("p", "momentum", real=True)
        
        # Newton's Second Law: F = ma
        self.add_equation(
            name="Newton's Second Law",
            equation=sp.Eq(F, m * a),
            description="The acceleration of an object is directly proportional to the net force acting on it and inversely proportional to its mass.",
            tags=["classical mechanics", "fundamental"]
        )
        
        # Conservation of Energy: E = constant
        self.add_equation(
            name="Conservation of Energy",
            equation=sp.Eq(E, sp.Symbol("constant", real=True)),
            description="The total energy of an isolated system remains constant over time.",
            tags=["fundamental", "conservation law"]
        )
        
        # Kinetic Energy: E = (1/2)mv^2
        self.add_equation(
            name="Kinetic Energy",
            equation=sp.Eq(E, 0.5 * m * v**2),
            description="The energy of an object due to its motion.",
            tags=["classical mechanics", "energy"]
        )
        
        # Momentum: p = mv
        self.add_equation(
            name="Momentum",
            equation=sp.Eq(p, m * v),
            description="The product of an object's mass and velocity.",
            tags=["classical mechanics", "fundamental"]
        )
        
        print("Initialized common physics equations.")