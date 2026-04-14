# XAINLP_lab

A research project for explainable AI in natural language processing.

## Overview

This project provides tools for working with and explaining NLP models, including text embedding models, explainers, and visualizers. The poster and the report of the project can be found in the ```XAI Poster``` and ```XAI_Report``` PDF files respectively.

## To run the code;
```bash
python3 main.py
```

## Features

- **Embedding Models**: Abstract interface for working with various text embedding models
  - Support for Sentence-BERT
  - Support for DPR (Dense Passage Retriever)
  - Support for LlamaIndex embeddings (OpenAI, local models, etc.)
  - Easily extendable to other embedding models thanks to abstraction class
- **Explainers**: Tools for explaining model predictions
  - SHAP explainer
  - LIME explainer
- **Visualizers**: Tools for visualizing explanations

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/yourusername/XAINLP_lab.git
cd XAINLP_lab
pip install -r requirements.txt
or
conda init
conda env create -f environment.yml
```
Since examples implemented in the jupyter-notebook, I would suggest you to use conda version to install the project dependencies. For windows development use environment_windows.yml instead for the commands.

### Activate Environment
```bash
conda activate .venv_conda
```

### Update Conda Environment
```bash
conda env update -f environment.yml --prune
```

### Export Environment
```bash
conda env export > environment.yml
```
Please don't forget to add newly added libraries to the environment.yml.

## Usage

### Embedding Models

The project provides a unified interface for working with different embedding models:

```python
from EmbeddingModels import SentenceBERTEmbedder, DPREmbedder, LlamaIndexEmbedder

# Using Sentence-BERT
sbert = SentenceBERTEmbedder("all-mpnet-base-v2")
embeddings = sbert.encode(["Hello, world!", "How are you?"])

# Using DPR
dpr = DPREmbedder()
query_embeddings = dpr.encode_queries(["What is the meaning of life?"])
doc_embeddings = dpr.encode_documents(["Life is what you make of it."])

# Using LlamaIndex with OpenAI (requires API key)
import os
llama_embedder = LlamaIndexEmbedder(
    model_name_or_path="text-embedding-3-small",
    api_key=os.environ.get("OPENAI_API_KEY")
)
embeddings = llama_embedder.encode(["What is LlamaIndex?"])

# Using LlamaIndex with a local model
local_embedder = LlamaIndexEmbedder(model_name_or_path="local:BAAI/bge-small-en-v1.5")
embeddings = local_embedder.encode(["Local embedding models are privacy-friendly."])

# Calculate similarity
similarity = sbert.similarity(embeddings[0:1], embeddings[1:2])
```

### Creating Custom Embedding Models

To implement a new embedding model, extend the `BaseEmbedder` class:

```python
from EmbeddingModels import BaseEmbedder
import numpy as np

class MyCustomEmbedder(BaseEmbedder):
    def load_model(self) -> None:
        # Load your model and tokenizer
        self._model = ...
        self._tokenizer = ...
    
    def encode(self, texts, batch_size=32, normalize=True, **kwargs) -> np.ndarray:
        # Implement encoding logic
        ...
        return embeddings
    
    @property
    def embedding_dimension(self) -> int:
        # Return the dimension of your embeddings
        return 768  # Example dimension
```

## Examples

See the `examples/` directory for example scripts demonstrating the usage of the library.

- `examples/embedding_models_example.py`: Demonstrates the use of different embedding models

- `examples/llama_index_embedder_example.py`: Demonstrates the use of LlamaIndex embedding models
