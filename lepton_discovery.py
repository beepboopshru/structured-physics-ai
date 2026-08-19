# lepton_discovery.py
# Module for discovering leptons using AI hypothesis generation

import numpy as np
from typing import List, Dict, Any
from hypothesis_generator import HypothesisGenerator
from physics_simulation import PhysicalObject

class LeptonDiscovery:
    def __init__(self):
        self.hypothesis_generator = HypothesisGenerator()
        self.known_leptons = ['electron', 'muon', 'tau', 'neutrino']
        self.particle_interaction_model = None
        self.exotic_particle_properties = {'mass_range': (0, 2000), 'charge_range': [-1, 0, 1], 'spin_range': [0, 0.5, 1]}
        
    def generate_lepton_hypotheses(self, particle_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate potential lepton hypotheses based on particle data"""
        # Analyze particle properties
        mass = particle_data.get('mass', 0)
        charge = particle_data.get('charge', 0)
        spin = particle_data.get('spin', 0)
        
        # Check for exotic particle properties
        if self._is_exotic_particle(particle_data):
            return self._generate_exotic_hypotheses(particle_data)
        
        # Generate hypotheses using AI
        hypotheses = []
        
        # Check for electron-like particles
        if abs(mass - 0.511) < 0.01 and abs(charge + 1) < 0.01:
            hypotheses.append({
                'type': 'electron',
                'confidence': 0.95
            })
        
        # Check for muon-like particles
        if abs(mass - 105.66) < 0.1 and abs(charge + 1) < 0.01:
            hypotheses.append({
                'type': 'muon',
                'confidence': 0.9
            })
        
        # Check for tau-like particles
        if abs(mass - 1776.86) < 1.0 and abs(charge + 1) < 0.01:
            hypotheses.append({
                'type': 'tau',
                'confidence': 0.85
            })
        
        # Check for neutrino-like particles
        if abs(mass) < 1e-6 and abs(charge) < 0.01:
            hypotheses.append({
                'type': 'neutrino',
                'confidence': 0.8
            })
        
        # Generate novel lepton hypotheses using AI
        novel_hypotheses = self.hypothesis_generator.generate(
            particle_data,
            constraints={'spin': 0.5, 'charge': [-1, 0]}
        )
        hypotheses.extend(novel_hypotheses)
        
        return hypotheses
    
    def validate_lepton(self, particle_data: Dict[str, Any]) -> bool:
        """Validate if a particle is a known lepton"""
        return particle_data.get('type') in self.known_leptons

    def _is_exotic_particle(self, particle_data: Dict[str, Any]) -> bool:
        """Check if particle has properties outside known lepton ranges"""
        mass = particle_data.get('mass', 0)
        charge = particle_data.get('charge', 0)
        spin = particle_data.get('spin', 0)
        
        return (mass < 0 or mass > 2000 or
                charge not in self.exotic_particle_properties['charge_range'] or
                spin not in self.exotic_particle_properties['spin_range'])

    def _generate_exotic_hypotheses(self, particle_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate hypotheses for potentially exotic particles"""
        hypotheses = []
        
        # Generate hypotheses based on exotic properties
        hypotheses.append({
            'type': 'exotic_lepton',
            'confidence': 0.7,
            'properties': {
                'mass': particle_data.get('mass'),
                'charge': particle_data.get('charge'),
                'spin': particle_data.get('spin')
            }
        })
        
        # Add AI-generated hypotheses
        exotic_hypotheses = self.hypothesis_generator.generate(
            particle_data,
            constraints=self.exotic_particle_properties
        )
        hypotheses.extend(exotic_hypotheses)
        
        return hypotheses
    
    def discover_leptons(self, particle_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Discover leptons from a set of particle data"""
        discovered_leptons = []
        
        for particle in particle_data:
            if self.validate_lepton(particle):
                discovered_leptons.append(particle)
            else:
                hypotheses = self.generate_lepton_hypotheses(particle)
                if hypotheses:
                    discovered_leptons.extend(hypotheses)
        
        return discovered_leptons