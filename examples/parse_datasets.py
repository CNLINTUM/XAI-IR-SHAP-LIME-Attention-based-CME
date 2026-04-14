"""
Example usage of embedding models in XAINLP_lab.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Generator
import json
from pathlib import Path

# Import embedding models and dataset/ dataloaders
from EmbeddingModels import BaseEmbedder, SentenceBERTEmbedder, DPREmbedder
from datasets import load_dataset
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, util

# Explainers
from lime.lime_text import LimeTextExplainer
import shap

def parse_sentence_transformers_ms_marco(split: str = "train",
                                         streaming: bool = False,
                                        ) -> Generator[Dict, None, None]:
    """
    Parse the sentence-transformers/msmarco dataset into useful format:
    {query_id, positive_id, negative_id, margin, score_pos, score_neg}
    Save only those rows with negative margin, interesting to study.
    """
    
    print("Parsing sentence-transformers/msmarco dataset...")
    bert_margin_mse = load_dataset("sentence-transformers/msmarco", "bert-ensemble-margin-mse", split=split, streaming=streaming)
    bert_mse = load_dataset("sentence-transformers/msmarco", "bert-ensemble-mse", split=split, streaming=streaming)
    print("datasets loaded...")

    bert_lookup = {(str(x['query_id']), str(x['passage_id'])): x['score'] for x in bert_mse}
    print("lookups prepared...")

    with open(Path('assets/output.jsonl'), 'w') as f:
        for item in bert_margin_mse:
            query_id = item.get("query_id", None)
            pos_id = item.get("positive_id", None)
            neg_id = item.get("negative_id", None)  
            margin = item.get("score", "0.0")  # Default to 0.0 if not present

            if not query_id or not pos_id or not neg_id:
                continue
        
            if margin>=0:
                continue

            score_pos = bert_lookup.get((query_id, pos_id), None)
            score_neg = bert_lookup.get((query_id, neg_id), None)

            if score_pos is None and score_neg is None:
                continue
            else:
                score_pos = float(margin) - float(score_neg) if score_pos is None else score_pos
                score_neg = float(margin) - float(score_pos) if score_neg is None else score_neg

            print(query_id, pos_id, neg_id, score_pos, score_neg, margin)

            entry = {
                "query_id": str(query_id),
                "pos_id": str(pos_id),
                "neg_id": str(neg_id),
                "margin": float(margin),
                "score_pos": float(score_pos),
                "score_neg": float(score_neg),
            }
            json_line = json.dumps(entry)
            f.write(json_line + '\n')


def get_interesting_topRows(split: str = "train", 
                           streaming: bool = False,
                           topk: int = 10
                           ) -> Generator[Dict, None, None]:
    """
    Parse the sentence-transformers/msmarco dataset into standardized format:
    {superclass, query, key, relevance_score}
    """
    corpus = load_dataset("sentence-transformers/msmarco", "corpus", split=split, streaming=streaming)
    queries = load_dataset("sentence-transformers/msmarco", "queries", split=split, streaming=streaming)
    print("datasets loaded...")

    query_lookup = {x["query_id"]: x["query"] for x in queries}
    corpus_lookup = {x["passage_id"]: x["passage"] for x in corpus}
    print("lookups prepared...")
    
    df = pd.read_json(Path('assets/sentence_msmarco_margin.jsonl'), lines=True)
    df = df.sort_values(by=['margin', 'score_pos'], ascending=[True, False])
    df = df[:topk]

    df["query"] = df['query_id'].astype(str).map(query_lookup)
    df["pos_ans"] = df["pos_id"].astype(str).map(corpus_lookup)
    df["neg_ans"] = df["neg_id"].astype(str).map(corpus_lookup)

    return df


def main():
    """
    Main function to demonstrate get_interesting_topRows().

    Check lotte and kilt_wikepedia datasets
        https://huggingface.co/datasets/colbertv2/lotte/viewer
        https://huggingface.co/datasets/facebook/kilt_wikipedia (Has category columns)
    """
    # parse_sentence_transformers_ms_marco(split="train", streaming=False)

    df = get_interesting_topRows(topk=1)
    print(df.head())

    sbert = SentenceTransformer("sentence-transformers/msmarco-MiniLM-L-6-v3")
    query_emb = sbert.encode(df.iloc[0]["query"])
    def predict_fn(ans):
        ans_embs = sbert.encode(ans)
        scores = [util.cos_sim(query_emb, emb).item() for emb in ans_embs]
        return np.array(scores).reshape(-1, 1)

    # LIME
    lime_explainer = LimeTextExplainer(class_names=["similarity"])
    lime_exp_pos = lime_explainer.explain_instance(
        df.iloc[0]["pos_ans"],
        predict_fn,
        labels=[0],           # Tell LIME which output to explain
        num_features=6
    )
    fig = lime_exp_pos.as_pyplot_figure(label=0)
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    main() 