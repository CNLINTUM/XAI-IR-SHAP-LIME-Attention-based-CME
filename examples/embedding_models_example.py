"""
Example usage of embedding models in XAINLP_lab.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from typing import List, Union

# Import embedding models
from EmbeddingModels import BaseEmbedder, SentenceBERTEmbedder, DPREmbedder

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
    Main function to demonstrate the embedding models.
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
    
    # Test with Sentence-BERT
    try:
        sbert = SentenceBERTEmbedder("all-MiniLM-L6-v2")  # Using a smaller model for quick example
        test_embedder(sbert, texts)
    except Exception as e:
        print(f"Could not test SentenceBERTEmbedder: {e}")
        print("Please install sentence-transformers: pip install sentence-transformers")
    
    # Test with DPR
    try:
        dpr = DPREmbedder()  # Using default model paths
        
        # For DPR, let's test the separate encoding for queries and documents
        queries = ["What does the fox do?", "Is the dog active?", "Tell me about AI technologies."]
        
        print("\nTesting DPR query and document encoders...")
        
        # Encode queries and documents
        query_embeddings = dpr.encode_queries(queries)
        doc_embeddings = dpr.encode_documents(texts)
        
        # Calculate similarity between queries and documents
        similarity_matrix = np.dot(query_embeddings, doc_embeddings.T)
        
        # Print similarity matrix
        print("\nQuery-Document Similarity Matrix:")
        for i, query in enumerate(queries):
            print(f"Query: {query}")
            for j, doc in enumerate(texts):
                print(f"  Doc {j+1}: {doc[:30]}... : {similarity_matrix[i][j]:.3f}")
    
    except Exception as e:
        print(f"Could not test DPREmbedder: {e}")
        print("Please install transformers: pip install transformers")

if __name__ == "__main__":
    main() 