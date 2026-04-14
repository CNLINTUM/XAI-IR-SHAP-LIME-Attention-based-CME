"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This file initializes the EmbeddingModels package.
    It contains the abstract base class for embedding models and the specific embedders.
"""

# Import base embedder class
from .base_embedder import BaseEmbedder

# Import specific embedders
from .sbert_embedder.sbert_embedder import SentenceBERTEmbedder
from .dpr_embedder.dpr_embedder import DPREmbedder
from .llama_embedder.llama_embedder import LlamaIndexEmbedder

# Define package exports
__all__ = [
    'BaseEmbedder',
    'SentenceBERTEmbedder',
    'DPREmbedder',
    'LlamaIndexEmbedder',
]