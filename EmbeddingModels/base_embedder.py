"""
@author: @BatuhanGQskt @Cursor
@date: 2025-05-17
@version: 0.1.0
@description:
    This file contains the abstract base class for embedding models.
    It defines the interface that all embedding models (SBERT, DPR, etc.) should implement.
"""
from abc import ABC, abstractmethod
from typing import List, Union, Dict, Any, Optional
import numpy as np

class BaseEmbedder(ABC):
    """
    Abstract base class that defines the interface for all embedding models.
    
    This class provides a consistent interface for different embedding models
    like Sentence-BERT, DPR, etc. to generate embeddings from text.
    """
    
    def __init__(self, model_name_or_path: str, max_seq_length: int = 128, **kwargs):
        """
        Initialize the embedding model.
        
        Args:
            model_name_or_path: The name or path of the pre-trained model
            max_seq_length: Maximum sequence length for the model
            **kwargs: Additional model-specific parameters
        """
        self.model_name_or_path = model_name_or_path
        self.max_seq_length = max_seq_length
        self._model = None
        self._tokenizer = None
        
    @abstractmethod
    def load_model(self) -> None:
        """
        Load the model and tokenizer from the specified path or name.
        This method should initialize self._model and self._tokenizer.
        """
        pass
    
    @abstractmethod
    def encode(self, texts: Union[str, List[str]], 
               batch_size: int = 32, 
               normalize: bool = True,
               **kwargs) -> np.ndarray:
        """
        Generate embeddings for the input texts.
        
        Args:
            texts: A single text or list of texts to encode
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the input texts
        """
        pass
    
    def encode_queries(self, queries: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        Generate embeddings for queries. Some models like DPR have separate encoders
        for queries and documents.
        
        By default, this calls encode(), but child classes can override this.
        
        Args:
            queries: A single query text or list of query texts to encode
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the queries
        """
        return self.encode(queries, **kwargs)
    
    def encode_documents(self, documents: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        Generate embeddings for documents. Some models like DPR have separate encoders
        for queries and documents.
        
        By default, this calls encode(), but child classes can override this.
        
        Args:
            documents: A single document text or list of document texts to encode
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the documents
        """
        return self.encode(documents, **kwargs)
    
    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Calculate the cosine similarity between two embedding arrays.
        
        Args:
            a: First embedding array
            b: Second embedding array
            
        Returns:
            numpy.ndarray: Cosine similarity between the inputs
        """
        if len(a.shape) == 1:
            a = a.reshape(1, -1)
        if len(b.shape) == 1:
            b = b.reshape(1, -1)
            
        # Normalize vectors if needed
        a_norm = np.linalg.norm(a, axis=1, keepdims=True)
        a = np.divide(a, a_norm, where=a_norm!=0)
        
        b_norm = np.linalg.norm(b, axis=1, keepdims=True)
        b = np.divide(b, b_norm, where=b_norm!=0)
        
        # Calculate dot product (cosine similarity for normalized vectors)
        return np.dot(a, b.T)
    
    @property
    def embedding_dimension(self) -> int:
        """
        Return the dimension of the embeddings.
        
        Returns:
            int: The embedding dimension
        """
        raise NotImplementedError("Child class must implement this property")
    
    @property
    def model(self):
        """
        Get the underlying model.
        
        Returns:
            The underlying model object
        """
        if self._model is None:
            self.load_model()
        return self._model
    
    @property
    def tokenizer(self):
        """
        Get the model's tokenizer.
        
        Returns:
            The tokenizer object
        """
        if self._tokenizer is None:
            self.load_model()
        return self._tokenizer 