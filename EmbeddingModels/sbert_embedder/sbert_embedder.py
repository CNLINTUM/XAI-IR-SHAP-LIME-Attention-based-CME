"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This file contains the implementation of the SentenceBERTEmbedder class.
    It is a subclass of the BaseEmbedder class and implements the encode method.
"""
from typing import List, Union, Optional
import numpy as np

from ..base_embedder import BaseEmbedder

class SentenceBERTEmbedder(BaseEmbedder):
    """
    Implementation of the BaseEmbedder for Sentence-BERT models.
    
    Sentence-BERT (SBERT) is a modification of the BERT model that uses siamese and
    triplet networks to derive semantically meaningful sentence embeddings.
    """
    
    def __init__(self, 
                 model_name_or_path: str = 'all-mpnet-base-v2', 
                 max_seq_length: int = 128,
                 device: Optional[str] = None,
                 **kwargs):
        """
        Initialize the SBERT embedder.
        
        Args:
            model_name_or_path: The name or path of the pre-trained SBERT model
            max_seq_length: Maximum sequence length for the model
            device: Device to use (e.g., 'cuda', 'cpu', or None for auto-detection)
            **kwargs: Additional model-specific parameters
        """
        super().__init__(model_name_or_path, max_seq_length, **kwargs)
        self.device = device
        self._embedding_dimension = None
    
    def load_model(self) -> None:
        """
        Load the SBERT model and tokenizer.
        
        Requires the sentence-transformers package.
        """
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name_or_path, device=self.device)
            self._model.max_seq_length = self.max_seq_length
            # SBERT handles tokenization internally, but we can access the tokenizer if needed
            self._tokenizer = self._model.tokenizer
            self._embedding_dimension = self._model.get_sentence_embedding_dimension()
        except ImportError:
            raise ImportError("Please install the sentence-transformers package: pip install sentence-transformers")
    
    def encode(self, texts: Union[str, List[str]], 
               batch_size: int = 32, 
               normalize: bool = True,
               **kwargs) -> np.ndarray:
        """
        Generate embeddings for the input texts using SBERT.
        
        Args:
            texts: A single text or list of texts to encode
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters passed to the SBERT model
            
        Returns:
            numpy.ndarray: The embeddings for the input texts
        """
        if self._model is None:
            self.load_model()
            
        # Convert single text to list for uniform processing
        if isinstance(texts, str):
            texts = [texts]
        
        # Pass kwargs to the SBERT model's encode method
        encoding_kwargs = {
            'batch_size': batch_size,
            'normalize_embeddings': normalize,
            **kwargs
        }
        
        # Generate embeddings
        embeddings = self._model.encode(texts, **encoding_kwargs)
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
            self._embedding_dimension = self._model.get_sentence_embedding_dimension()
        return self._embedding_dimension 