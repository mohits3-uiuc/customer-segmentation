"""
Pipeline Configuration Management
Handles loading and validation of pipeline configurations.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)

class PipelineConfigManager:
    """
    Manages pipeline configuration loading and validation.
    """
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self._configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Args:
            config_name: Name of config file (without .yaml extension)
            
        Returns:
            Configuration dictionary
        """
        if config_name in self._configs:
            return self._configs[config_name]
        
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
                self._configs[config_name] = config
                logger.info(f"Loaded configuration: {config_name}")
                return config
                
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file {config_path}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading configuration file {config_path}: {e}")
            raise
    
    def get_pipeline_config(self) -> Dict[str, Any]:
        """Get complete pipeline configuration."""
        configs = {
            'model_config': self.load_config('model_config'),
            'data_config': self.load_config('data_config'),
            'aws_config': self.load_config('aws_config')
        }
        return configs
    
    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        """
        Validate configuration structure.
        
        Args:
            config: Configuration dictionary to validate
            
        Returns:
            List of validation errors
        """
        errors = []
        
        required_sections = [
            'data_ingestion',
            'data_validation', 
            'preprocessing',
            'feature_engineering',
            'models',
            'evaluation'
        ]
        
        for section in required_sections:
            if section not in config:
                errors.append(f"Missing required section: {section}")
        
        return errors
    
    def update_config(self, config_name: str, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            config_name: Name of configuration to update
            updates: Dictionary of updates to apply
        """
        config = self.load_config(config_name)
        config.update(updates)
        self._configs[config_name] = config
    
    def save_config(self, config_name: str, config: Dict[str, Any]):
        """
        Save configuration to file.
        
        Args:
            config_name: Name of configuration file
            config: Configuration dictionary to save
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        try:
            with open(config_path, 'w') as file:
                yaml.dump(config, file, default_flow_style=False, indent=2)
                logger.info(f"Saved configuration: {config_name}")
                
        except Exception as e:
            logger.error(f"Error saving configuration {config_path}: {e}")
            raise