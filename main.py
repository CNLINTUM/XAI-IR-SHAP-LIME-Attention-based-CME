"""
Main entry point for the XAINLP_lab project.
"""
import numpy as np
import time
from ExModels.logger import Logger
from ExModels.Explainers.Shap.shap_explainer import ShapExplainer
from ExModels.Explainers.Lime.lime_explainer import LimeExplainer
from ExModels.Explainers.CME.cme_explainer import CausalMediationExplainer
from ExModels.Explainers.Attention.attention_explainer import AttentionExplainer
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from datasets import load_dataset
from examples.parse_datasets import get_interesting_topRows


MODEL_TYPE = "cross-encoder" # "cross-encoder" or "bi-encoder"

if MODEL_TYPE == "cross-encoder":
    # CrossEncoder: outputs only the similarity score
    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
elif MODEL_TYPE == "bi-encoder":
    # Bi-Encoder: outputs embeddings, we will calculate similarity scores
    encoder_model = SentenceTransformer("sentence-transformers/msmarco-MiniLM-L-6-v3")
else:
    raise ValueError("Model type not defined")


def predict_fn(texts, query):
    """
    Takes a list of text inputs and returns a list of similarity scores w.r.t the query.
    Query arg is set before passing to explanation functions.
    Must return an array of shape (n_texts, n_classes=1)
    """
    if MODEL_TYPE == "cross-encoder":
        inputs = [[query, text] for text in texts]
        scores = encoder_model.predict(inputs)
        return np.array(scores, dtype=np.float32).reshape(-1, 1)
    
    if MODEL_TYPE == "bi-encoder":
        query_emb = encoder_model.encode(query)
        text_embs = encoder_model.encode(texts)
        scores = [util.cos_sim(query_emb, text_emb).item() for text_emb in text_embs]
        return np.array(scores, dtype=np.float32).reshape(-1, 1)

def IR_with_msmarco(query, passages, topk=None):
    """
    Retrieve top-k MS-Marco passages sorted by similarity score for a given query using the encoder model.
    If topk is None, returns all passages sorted by score.
    """    
    passage_texts = passages["passage_text"]
    passage_labels = passages["is_selected"]

    scores = predict_fn(passage_texts, query)
    sorted_indices = np.argsort(scores, axis=0)[::-1].flatten()
    top_indices = sorted_indices if topk is None else sorted_indices[:topk]

    passages = [passage_texts[i] for i in top_indices]
    labels = [passage_labels[i] for i in top_indices]
    selected_scores = scores[top_indices]
    
    return passages, labels, selected_scores

def predict_fn_with_reference(texts, query, reference, boolean:bool):
    """
    Takes a list of text inputs and returns a list of similiarity score differences calculated as:
        boolean=False -> similarity_score(query, text) - similarity_score(query, ref_text)
        boolean=True -> similarity_score(query, text) >= similarity_score(query, ref_text)
    query, reference=[ref_text, ref_label] and boolean args are set before passing to explanation functions.
    Must return an array of shape (n_texts, n_classes=1)
    """
    ref_text, _ = reference
    
    scores = predict_fn(texts, query)
    if MODEL_TYPE == "cross-encoder":
        ref_score = encoder_model.predict([query, ref_text])
    if MODEL_TYPE == "bi-encoder":
        query_emb = encoder_model.encode(query)
        ref_score = util.cos_sim(query_emb, encoder_model.encode(ref_text)).item()

    if not boolean:
        score_diffs = scores - np.float32(ref_score)
    else:
        score_diffs = scores >= np.float32(ref_score)
        score_diffs = np.array(score_diffs, dtype=np.uint8)
    return score_diffs

def main():
    logger = Logger.setup_logger("main", "DEBUG", log_to_file=True)

    # Load dataset
    dataset = load_dataset("ms_marco", "v2.1")
    train_data = dataset["train"]

    # Initialize SHAP explainer
    shap_explainer = ShapExplainer(
        model=predict_fn,
        tokenizer=None,
        log_level="DEBUG",
        log_to_file=True
        )
        
    # Initialize LIME Explainer
    num_features = 10 # number of words in the input to be explained
    num_samples = 500 # number of text samples synthetically generated for explanation, affects execution time
    lime_explainer = LimeExplainer(
        model=predict_fn,
        tokenizer=None,
        log_level="DEBUG",
        log_to_file=True,
        num_features = num_features,
        num_samples = num_samples
    )

    # Initialize ATEENTION CME Explainer
    attn_explainer = AttentionExplainer(
        model=encoder_model,
        tokenizer=getattr(encoder_model, "tokenizer", None),
        kwargs={"layer": -1, "normalize": True},
        log_level="DEBUG",
        log_to_file=True
    )

    cme_explainer = CausalMediationExplainer(
        model=encoder_model,
        tokenizer=getattr(encoder_model, "tokenizer", None),
        kwargs={"layer": -1, "normalize": True},
        log_level="DEBUG",
        log_to_file=True
    )

    
    # HTML headings
    html_styles = "<head><style>h1{text-align: center;}h2{text-align: center;}" \
        "p{text-align: center;font-size: 18px; font-weight: normal;}</style></head>"
    heading_lime = f"<h1>Lime Explanations with {MODEL_TYPE}<h1>"
    heading_shap = f"<h1>SHAP explanations with {MODEL_TYPE}<h1>"
    heading_abs = "<h2>Positive-negative text pair - Absolute explanations</h2>"
    heading_rel = "<h2>Positive-negative text pair - Relative explanations</h2>"
    heading_rel_vals = "<p>--Explained with value similarity scores--</p>"
    heading_rel_bool = "<p>--Explained with boolean similarity scores--<p>"

    for i in range(300):
        # For 300, we have 5 uniques cases for both encoder models
        query = train_data[i]['query']
        passages = train_data[i]['passages']

        # HTML details
        detail_query = f"<p>Query: {query}<p>"

        # Perform Information Retrieval
        passage_texts, labels, scores = IR_with_msmarco(query, passages, topk=None)
        # top_result = passage_texts[0], labels[0], scores[0]
        positives = [(text, 1, score.item()) for text, label, score in zip(passage_texts, labels, scores) if label == 1]
        negatives = [(text, 0, score.item()) for text, label, score in zip(passage_texts, labels, scores) if label == 0]

        # Initialize interesting cases
        case_0 = case_1 = case_2 = None
        if positives and negatives:
            case_0 = (positives[0], negatives[-1]) # Best score positive text with worst score negative text
            case_1 = (positives[0], negatives[0]) # Best score positive text with best score negative text
            case_2 = (positives[-1], negatives[0]) # Best score negative text with score worst positive text
        
        cases = [case_0, case_1, case_2]
        # Check if all cases are unique
        if len(set(cases)) == len(cases):
            logger.info(f"row_id: {i}, Query: {query}")
        else:
            continue
        
        for j, case in enumerate(cases):
            logger.info(f"Explaining Case_{j} with SHAP and LIME")

            (pos_text, pos_label, _), (neg_text, neg_label,_) = case
            pos_ref = [pos_text, pos_label]
            neg_ref = [neg_text, neg_label]

            # HTML details
            detail_pos_text = f"<p>Positive text: {pos_text}<p>"
            detail_neg_text = f"<p>Negative Text: {neg_text}<p>"

            """
            SHAP Explanations:
                Explain postive and negative text pairs for a given query 
                Explainations - both absolute and relative to its pair
            """ 


            # SHAP Absolute explanations
            shap_explainer.model = lambda x: predict_fn(x, query)
            abs_pos_html = shap_explainer.visualize(
                shap_values = shap_explainer.explain([pos_text]),
                output_path = None,
                title = "Positive text explanation"
                )
            abs_neg_html = shap_explainer.visualize(
                shap_values = shap_explainer.explain([neg_text]),
                output_path = None,
                title = "Negative text explanation"
                )
            

            # SHAP Relative explanations - with value similarity scores
            shap_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=neg_ref, boolean=False)
            rel_vals_pos_html = shap_explainer.visualize(

                shap_values = shap_explainer.explain([pos_text]),
                output_path = None,
                title = "Positive text explanation"
                )

            shap_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=pos_ref, boolean=False)
            rel_vals_neg_html = shap_explainer.visualize(

                shap_values = shap_explainer.explain([neg_text]),
                output_path = None,
                title = "Negative text explanation"
                )

            
            # SHAP Relative explanations - with boolean similarity scores
            shap_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=neg_ref, boolean=True)
            rel_bool_pos_html = shap_explainer.visualize(
                shap_values = shap_explainer.explain([pos_text]),
                output_path = None,
                title = "Positive text explanation"
                )
            shap_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=pos_ref, boolean=True)
            rel_bool_neg_html = shap_explainer.visualize(
                shap_values = shap_explainer.explain([neg_text]),
                output_path = None,
                title = "Negative text explanation"
                )
            
            # Save SHAP explanations to HTML files
            with open(f"outputs/shapExp_{MODEL_TYPE}_row{i}_case{j}.html", "w", encoding="utf-8") as f:

                f.write(f"\
                        <html>{html_styles}\
                        <body>{heading_shap+\
                        detail_query + detail_pos_text + detail_neg_text+\
                        heading_abs + abs_pos_html + abs_neg_html+\

                        heading_rel + heading_rel_vals + rel_vals_pos_html + rel_vals_neg_html+\
                        heading_rel + heading_rel_bool + rel_bool_pos_html + rel_bool_neg_html\

                        }</body>\
                        </html>"
                        )

            """
            LIME Explanations:
                Explain postive and negative text pairs for a given query 
                Explainations - both absolute and relative to its pair
            """


            # LIME Absolute explanations
            lime_explainer.model=lambda x: predict_fn(x, query)
            abs_pos_html = lime_explainer.visualize(
                explanations = lime_explainer.explain(pos_text),

                output_path = None,
                title = "Positive text explanation"
                )
            abs_neg_html = lime_explainer.visualize(

                explanations = lime_explainer.explain(neg_text),

                output_path = None,
                title = "Negative text explanation"
                )
            

            # LIME Relative explanations - with value similarity scores
            lime_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=neg_ref, boolean=False)
            rel_vals_pos_html = lime_explainer.visualize(
                explanations = lime_explainer.explain(pos_text),
                output_path = None,
                title = "Positive text explanation"
                )
            lime_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=pos_ref, boolean=False)
            rel_vals_neg_html = lime_explainer.visualize(
                explanations = lime_explainer.explain(neg_text),
                output_path = None,
                title = "Negative text explanation"
                )
            
            # LIME Relative explanations - with boolean similarity scores
            lime_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=neg_ref, boolean=False)
            rel_bool_pos_html = lime_explainer.visualize(
                explanations = lime_explainer.explain(pos_text),
                output_path = None,
                title = "Positive text explanation"
                )
            lime_explainer.model = lambda x: predict_fn_with_reference(x, query, reference=pos_ref, boolean=False)
            rel_bool_neg_html = lime_explainer.visualize(
                explanations = lime_explainer.explain(neg_text),
                output_path = None,
                title = "Negative text explanation"
                )
            
            # Save LIME explanations to HTML files
            with open(f"outputs/limeExp_{MODEL_TYPE}_row{i}_case{j}.html", "w", encoding="utf-8") as f:

                f.write(f"\
                        <html>{html_styles}\
                        <body>{heading_lime+\
                        detail_query + detail_pos_text + detail_neg_text+\
                        heading_abs + abs_pos_html + abs_neg_html+\
                        heading_rel + heading_rel_vals + rel_vals_pos_html + rel_vals_neg_html+\
                        heading_rel + heading_rel_bool + rel_bool_pos_html + rel_bool_neg_html\
                        }</body>\
                        </html>"
                        )

            
            # CME + Attention for the same case ---
            text_pos = f"{query} [SEP] {pos_text}"
            text_neg = f"{query} [SEP] {neg_text}"

            # --- CME ---
            try:
                t0 = time.perf_counter()
                cme_result = cme_explainer.explain(text_pos, text_neg)
                cme_result["text_pos"] = text_pos
                cme_result["text_neg"] = text_neg

                cme_explainer.visualize(
                    cme_result,
                    query=query,
                    output_path=f"outputs/cme_row{i}_case{j}.html"
                )
                # JSON
                import json
                with open(f"outputs/cme_row{i}_case{j}.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in cme_result.items()},
                        f, ensure_ascii=False, indent=2
                    )
                logger.info(f"CME (pair) total time: {time.perf_counter() - t0:.3f}s")
            except Exception as e:
                logger.error(f"CME failed on row {i} case {j}: {e}")

            # --- Attention ---
            try:
                t0 = time.perf_counter()
                attn_result = attn_explainer.explain_pair(text_pos, text_neg)

                # visualize_pair
                if hasattr(attn_explainer, "visualize_pair"):
                    attn_explainer.visualize_pair(attn_result, output_path=f"outputs/attention_row{i}_case{j}.html")
                else:
                    attn_explainer.visualize(attn_result, output_path=f"outputs/attention_row{i}_case{j}.html")

                # JSON
                import json
                with open(f"outputs/attention_row{i}_case{j}.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in attn_result.items()},
                        f, ensure_ascii=False, indent=2
                    )
                logger.info(f"Attention (pair) total time: {time.perf_counter() - t0:.3f}s")
            except Exception as e:
                logger.error(f"Attention failed on row {i} case {j}: {e}")


    logger.info("All explanations done.")

if __name__ == "__main__":
    main()