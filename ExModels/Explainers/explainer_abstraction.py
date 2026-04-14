"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This module contains the abstract base class for explainers.
    It defines the interface that all explainers (SHAP, LIME, etc.) should implement.

@updated: 2025-05-17
@updated_by: @BatuhanGQskt
@updated_version: 0.1.1
@updated_description:
    - Added a description of the module.
    - Added logging capabilities to the Explainer class.
"""

from abc import ABC, abstractmethod
from typing import Union
from ..logger import Logger
from .types import LimeExplainerConfig, ShapExplainerConfig

class Explainer(ABC):
    """
    Abstract base class for explainers.
    
    This class defines the interface that all explainers should implement.
    Specific explainer implementations (e.g., SHAP, LIME) should inherit from this class.
    """
    
    def __init__(self, model,  kwargs: Union[LimeExplainerConfig, ShapExplainerConfig], tokenizer = None, log_level='INFO', log_to_file=False):
        """
        Initialize the explainer.
        
        Args:
            model: The model to explain
            tokenizer: The tokenizer used with the model
            log_level (str): Logging level, defaults to 'INFO'
            log_to_file (bool): Whether to log to a file, defaults to False
            **kwargs: Additional arguments specific to the explainer
        """
        self.model = model
        self.tokenizer = tokenizer
        
        # Set up logger
        self.logger = Logger.setup_logger(
            name=self.__class__.__name__,
            level=log_level,
            log_to_file=log_to_file
        )
        
        self.logger.info(f"Initializing {self.__class__.__name__} explainer")
        self._setup(kwargs)
    
    @abstractmethod
    def _setup(self, kwargs: Union[LimeExplainerConfig, ShapExplainerConfig]):
        """
        Set up the explainer with model-specific configurations.
        
        Args:
            **kwargs: Additional arguments specific to the explainer
        """
        raise NotImplementedError("The 'setup' method must be implemented by subclasses.")
    
    @abstractmethod
    def tokenize_data(self, data, **kwargs):
        """
        Tokenize the data.
        
        Args:
            data: The data to tokenize
            **kwargs: Additional arguments specific to the tokenization method
            
        Returns:
            Tokenized data
        """
        self.logger.debug(f"Tokenizing data: {type(data)}")
        raise NotImplementedError("The 'setup' method must be implemented by subclasses.")

    @abstractmethod
    def explain(self, data, **kwargs):
        """
        Generate explanations for the given data.
        
        Args:
            data: The data to explain
            **kwargs: Additional arguments specific to the explanation method
            
        Returns:
            Explanation object or values
        """
        self.logger.info(f"Generating explanations for data: {type(data)}")
        raise NotImplementedError("The 'setup' method must be implemented by subclasses.")
    
    @abstractmethod
    def visualize(self, explanations, **kwargs):
        """
        Visualize the explanations.
        
        Args:
            explanations: The explanations to visualize
            **kwargs: Additional arguments specific to the visualization method
        """
        self.logger.info("Visualizing explanations")
        raise NotImplementedError("The 'setup' method must be implemented by subclasses.")
