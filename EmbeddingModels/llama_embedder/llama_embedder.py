"""
@author: XAINLP_lab
@date: 2025-05-18
@version: 0.1.0
@description:
    This file contains the LlamaIndexEmbedder class, which implements the BaseEmbedder
    interface using LlamaIndex embedding models.
"""
from typing import List, Union, Optional
import numpy as np

from ..base_embedder import BaseEmbedder

class LlamaIndexEmbedder(BaseEmbedder):
    """
    Implementation of BaseEmbedder for LlamaIndex embedding models.
    
    This class provides a wrapper around LlamaIndex embedding models to make them
    compatible with the BaseEmbedder interface.
    """
    
    def __init__(self, 
                 model_name_or_path: str = "text-embedding-ada-002",
                 max_seq_length: int = 512,
                 api_key: Optional[str] = None,
                 embed_batch_size: int = 10,
                 **kwargs):
        """
        Initialize the LlamaIndex embedder.
        
        Args:
            model_name_or_path: The name of the embedding model to use. Default is OpenAI's "text-embedding-ada-002".
                Can be any model supported by LlamaIndex (e.g., "local:BAAI/bge-small-en-v1.5").
            max_seq_length: Maximum sequence length for the model
            api_key: API key (for hosted models like OpenAI)
            embed_batch_size: Batch size for embedding multiple texts
            **kwargs: Additional parameters passed to the embedding model
        """
        super().__init__(model_name_or_path, max_seq_length, **kwargs)
        self.api_key = api_key
        self.embed_batch_size = embed_batch_size
        self.model_kwargs = kwargs
        self._embedding_dimension = None
    
    def load_model(self) -> None:
        """
        Load the LlamaIndex embedding model.
        
        Requires the llama_index package.
        """
        try:
            from llama_index.embeddings import resolve_embed_model
            
            # Prepare model initialization parameters
            model_params = {
                "model_name": self.model_name_or_path,
                "embed_batch_size": self.embed_batch_size,
            }
            
            # Add API key if provided
            if self.api_key:
                model_params["api_key"] = self.api_key
            
            # Add any additional kwargs
            model_params.update(self.model_kwargs)
            
            # Initialize the model
            self._model = resolve_embed_model(model_params["model_name"], **model_params)
            
            # Determine embedding dimension by generating a test embedding
            test_embedding = self._model.get_text_embedding("test")
            self._embedding_dimension = len(test_embedding)
            
        except ImportError:
            raise ImportError("Please install the llama_index package: pip install llama-index")
    
    def encode(self, texts: Union[str, List[str]], 
               batch_size: Optional[int] = None, 
               normalize: bool = True,
               **kwargs) -> np.ndarray:
        """
        Generate embeddings for the input texts using LlamaIndex.
        
        Args:
            texts: A single text or list of texts to encode
            batch_size: Batch size for encoding (overrides self.embed_batch_size if provided)
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the input texts
        """
        if self._model is None:
            self.load_model()
        
        # Convert single text to list for uniform processing
        if isinstance(texts, str):
            texts = [texts]
        
        # Use provided batch size or default to self.embed_batch_size
        effective_batch_size = batch_size if batch_size is not None else self.embed_batch_size
        
        # LlamaIndex handles batching internally with effective_batch_size
        # Process in batches ourselves to avoid potential memory issues with large datasets
        all_embeddings = []
        for i in range(0, len(texts), effective_batch_size):
            batch_texts = texts[i:i + effective_batch_size]
            
            # Generate embeddings for the batch using LlamaIndex's get_text_embedding_batch
            batch_embeddings = self._model.get_text_embedding_batch(batch_texts)
            
            # Convert to numpy array
            batch_embeddings = np.array(batch_embeddings)
            
            # Normalize if requested
            if normalize:
                batch_embeddings = batch_embeddings / np.linalg.norm(
                    batch_embeddings, axis=1, keepdims=True
                )
            
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all batches
        embeddings = np.vstack(all_embeddings)
        return embeddings
    
    @property
    def embedding_dimension(self) -> int:
        """
        Get the dimension of the embeddings.
        
        Returns:
            int: The embedding dimension
        """
        if self._embedding_dimension is None:
            if self._model is None:
                self.load_model()
        return self._embedding_dimension 