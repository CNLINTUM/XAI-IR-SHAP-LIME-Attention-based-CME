"""
Example usage of LlamaIndex embeddings in XAINLP_lab.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os
from typing import List, Union
from dotenv import load_dotenv

# Load environment variables (for API keys)
load_dotenv()

# Import embedding models
from EmbeddingModels import BaseEmbedder, LlamaIndexEmbedder

def plot_embeddings(embeddings: np.ndarray, labels: List[str], title: str = "Embeddings PCA") -> None:
    """
    Plot embeddings in 2D using PCA.
    
    Args:
        embeddings: Numpy array of embeddings
        labels: Text labels for each embedding
        title: Plot title
    """
    # Reduce to 2 dimensions with PCA
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], marker='o')
    
    # Add labels
    for i, label in enumerate(labels):
        plt.annotate(label, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                    fontsize=9, alpha=0.7)
    
    plt.title(title)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_').lower()}.png")
    plt.close()

def test_embedder(embedder: BaseEmbedder, texts: List[str]) -> None:
    """
    Test an embedding model with example texts.
    
    Args:
        embedder: The embedding model to test
        texts: List of texts to encode
    """
    print(f"Testing {embedder.__class__.__name__}...")
    
    # Generate embeddings
    embeddings = embedder.encode(texts)
    print(f"Generated {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
    
    # Calculate similarity matrix
    similarity_matrix = embedder.similarity(embeddings, embeddings)
    
    # Print similarity matrix
    print("\nSimilarity Matrix:")
    for i, text1 in enumerate(texts):
        for j, text2 in enumerate(texts):
            print(f"Sim({text1[:15] + '...', text2[:15] + '...'}) = {similarity_matrix[i][j]:.3f}")
    
    # Visualize embeddings
    plot_embeddings(embeddings, [t[:20] + "..." for t in texts], 
                    title=f"{embedder.__class__.__name__} Embeddings")

def main():
    """
    Main function to demonstrate LlamaIndex embedding models.
    """
    # Sample texts
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast auburn fox leaps above the sleepy canine.",
        "The dog was too lazy to move.",
        "Artificial intelligence is revolutionizing technology.",
        "Machine learning algorithms are improving rapidly.",
        "Neural networks have achieved impressive results in computer vision."
    ]
    
    # Example 1: Using OpenAI embeddings through LlamaIndex
    # For this, you need an OpenAI API key set in your environment
    try:
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            # Using OpenAI's embedding model (requires API key)
            print("Testing OpenAI embeddings with LlamaIndex...")
            openai_embedder = LlamaIndexEmbedder(
                model_name_or_path="text-embedding-3-small",
                api_key=api_key
            )
            test_embedder(openai_embedder, texts)
        else:
            print("OPENAI_API_KEY not found in environment. Skipping OpenAI embedding test.")
    except Exception as e:
        print(f"Error with OpenAI embeddings: {e}")
    
    # Example 2: Using a local Hugging Face model through LlamaIndex
    try:
        print("\nTesting local embeddings with LlamaIndex...")
        # Local embedding model (no API key needed)
        local_embedder = LlamaIndexEmbedder(
            model_name_or_path="local:BAAI/bge-small-en-v1.5"
        )
        test_embedder(local_embedder, texts)
    except Exception as e:
        print(f"Error with local embeddings: {e}")
        print("Make sure to install the required packages: pip install llama-index sentence-transformers")
    
    # Example 3: Using LlamaIndex's default embedding model
    try:
        print("\nTesting default LlamaIndex embeddings...")
        default_embedder = LlamaIndexEmbedder()
        test_embedder(default_embedder, texts)
    except Exception as e:
        print(f"Error with default LlamaIndex embeddings: {e}")

if __name__ == "__main__":
    main() 