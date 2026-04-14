"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This file contains the implementation of the DPREmbedder class.
    It is a subclass of the BaseEmbedder class and implements the encode method.
"""
from typing import List, Union, Optional, Dict, Any
import numpy as np

from ..base_embedder import BaseEmbedder

class DPREmbedder(BaseEmbedder):
    """
    Implementation of the BaseEmbedder for Dense Passage Retriever (DPR) models.
    
    DPR uses two separate BERT encoders (for queries and passages) trained with contrastive learning
    to produce embeddings that can be compared with dot-product similarity.
    """
    
    def __init__(self, 
                 model_name_or_path: str = 'facebook/dpr-question_encoder-single-nq-base',
                 passage_model_name_or_path: Optional[str] = None,
                 max_seq_length: int = 256,
                 device: Optional[str] = None,
                 **kwargs):
        """
        Initialize the DPR embedder.
        
        Args:
            model_name_or_path: The name or path of the pre-trained query encoder
            passage_model_name_or_path: The name or path of the pre-trained passage encoder
                (if None, will use facebook/dpr-ctx_encoder-single-nq-base)
            max_seq_length: Maximum sequence length for the model
            device: Device to use (e.g., 'cuda', 'cpu', or None for auto-detection)
            **kwargs: Additional model-specific parameters
        """
        super().__init__(model_name_or_path, max_seq_length, **kwargs)
        
        self.device = device
        self.passage_model_name = passage_model_name_or_path or 'facebook/dpr-ctx_encoder-single-nq-base'
        
        # Will hold the query encoder
        self._model = None
        # Will hold the passage encoder
        self._passage_model = None
        # Will hold the tokenizer (same for both encoders)
        self._tokenizer = None
        self._embedding_dimension = None
    
    def load_model(self) -> None:
        """
        Load the DPR models (query encoder and passage encoder) and tokenizer.
        
        Requires the transformers package.
        """
        try:
            import torch
            from transformers import DPRQuestionEncoder, DPRContextEncoder, DPRConfig, AutoTokenizer
            
            # Set device
            device = self.device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Load query encoder
            self._model = DPRQuestionEncoder.from_pretrained(self.model_name_or_path)
            self._model.to(device)
            self._model.eval()
            
            # Load passage encoder
            self._passage_model = DPRContextEncoder.from_pretrained(self.passage_model_name)
            self._passage_model.to(device)
            self._passage_model.eval()
            
            # Load tokenizer (same for both encoders)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            
            # Get embedding dimension from the model config
            config = self._model.config
            self._embedding_dimension = config.hidden_size
            
        except ImportError:
            raise ImportError("Please install the transformers package: pip install transformers")
    
    def _encode_with_model(self, 
                          texts: Union[str, List[str]], 
                          model: Any, 
                          batch_size: int = 8, 
                          normalize: bool = True,
                          **kwargs) -> np.ndarray:
        """
        Internal method to encode texts with a specific model.
        
        Args:
            texts: A single text or list of texts to encode
            model: The model to use for encoding (query or passage encoder)
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the input texts
        """
        import torch
        
        # Convert single text to list for uniform processing
        if isinstance(texts, str):
            texts = [texts]
        
        # Process in batches
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self._tokenizer(
                batch_texts,
                max_length=self.max_seq_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            # Move inputs to the same device as the model
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate embeddings
            with torch.no_grad():
                outputs = model(**inputs)
                # Get the pooled output as embedding
                batch_embeddings = outputs.pooler_output
            
            # Move to CPU and convert to numpy
            batch_embeddings = batch_embeddings.cpu().numpy()
            
            # Normalize if requested
            if normalize:
                batch_embeddings = batch_embeddings / np.linalg.norm(
                    batch_embeddings, axis=1, keepdims=True
                )
            
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all batches
        embeddings = np.vstack(all_embeddings)
        return embeddings
    
    def encode(self, texts: Union[str, List[str]], 
               batch_size: int = 8, 
               normalize: bool = True,
               **kwargs) -> np.ndarray:
        """
        Generate embeddings for the input texts using DPR query encoder.
        By default, this encodes using the query encoder.
        
        Args:
            texts: A single text or list of texts to encode
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the input texts
        """
        if self._model is None:
            self.load_model()
            
        return self._encode_with_model(texts, self._model, batch_size, normalize, **kwargs)
    
    def encode_queries(self, queries: Union[str, List[str]], 
                      batch_size: int = 8, 
                      normalize: bool = True,
                      **kwargs) -> np.ndarray:
        """
        Generate embeddings for queries using the DPR query encoder.
        
        Args:
            queries: A single query text or list of query texts to encode
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the queries
        """
        if self._model is None:
            self.load_model()
            
        return self._encode_with_model(queries, self._model, batch_size, normalize, **kwargs)
    
    def encode_documents(self, documents: Union[str, List[str]], 
                        batch_size: int = 8, 
                        normalize: bool = True,
                        **kwargs) -> np.ndarray:
        """
        Generate embeddings for documents using the DPR passage encoder.
        
        Args:
            documents: A single document text or list of document texts to encode
            batch_size: Batch size for encoding
            normalize: Whether to normalize the embeddings
            **kwargs: Additional encoding parameters
            
        Returns:
            numpy.ndarray: The embeddings for the documents
        """
        if self._passage_model is None:
            self.load_model()
            
        return self._encode_with_model(documents, self._passage_model, batch_size, normalize, **kwargs)
    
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