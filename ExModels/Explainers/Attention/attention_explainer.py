"""
@author: Penglin
@date: 2025-08-09
@version: 0.4.0
@description:
    An attention-based explainer with positive/negative comparison support.
    Includes visualization of individual scores, difference, and attention matrix.
"""

import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import base64
import time
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from io import BytesIO
from matplotlib.colors import Normalize
from matplotlib import cm
from ..explainer_abstraction import Explainer
from ..types import AttentionExplainerConfig

class AttentionExplainer(Explainer):
    def _setup(self, kwargs: AttentionExplainerConfig):
        self.layer = kwargs.get("layer", -1)
        self.head = kwargs.get("head", None)
        self.normalize = kwargs.get("normalize", True)
        self.logger.info(f"AttentionExplainer config - layer: {self.layer}, head: {self.head}, normalize: {self.normalize}")

    def tokenize_data(self, data, **kwargs):
        if self.tokenizer:
            return self.tokenizer(data, return_tensors="pt", padding=True, truncation=True)
        return data

    def explain(self, data, **kwargs):
        t0 = time.perf_counter()
        try:
            inputs = self.tokenize_data(data)
            inputs = {k: v.to(self.model.device) if torch.is_tensor(v) else torch.tensor(v).to(self.model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            attn = attentions[self.layer]  # [batch, heads, seq_len, seq_len]
            attn = attn[:, self.head] if self.head is not None else attn.mean(dim=1)
            token_matrix = attn[0].cpu().numpy()
            attn_scores = token_matrix[0]
            if self.normalize:
                attn_scores = attn_scores / (attn_scores.sum() + 1e-8)
            tokens = self.model.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            return list(zip(tokens, attn_scores.tolist())), token_matrix
        except Exception as e:
            self.logger.error(f"Attention extraction failed: {e}")
            return [], None
        finally:
            t1 = time.perf_counter()
            self.logger.info(f"Explanation time (attention/explain): {t1 - t0:.3f}s")


    def explain_pair(self, text_pos, text_neg, tokens=None):
        t0 = time.perf_counter()
        explanation_pos, matrix_pos = self.explain(text_pos)
        explanation_neg, matrix_neg = self.explain(text_neg)

        tokens_pos, scores_pos = zip(*explanation_pos)
        tokens_neg, scores_neg = zip(*explanation_neg)

        if tokens:
            min_len = min(len(tokens), len(scores_pos), len(scores_neg))
            tokens = tokens[:min_len]
            scores_pos = scores_pos[:min_len]
            scores_neg = scores_neg[:min_len]
            matrix_pos = matrix_pos[:min_len, :min_len]
            matrix_neg = matrix_neg[:min_len, :min_len]
        else:
            tokens_pos = list(tokens_pos)
            tokens_neg = list(tokens_neg)

            if tokens_pos != tokens_neg:
                self.logger.warning("Token mismatch — truncating to minimal common length")
            min_len = min(len(tokens_pos), len(tokens_neg))
            scores_pos = scores_pos[:min_len]
            scores_neg = scores_neg[:min_len]
            matrix_pos = matrix_pos[:min_len, :min_len]
            matrix_neg = matrix_neg[:min_len, :min_len]

        diff_scores = np.array(scores_pos) - np.array(scores_neg)

        result = {
            "tokens_pos": tokens_pos[:min_len],
            "tokens_neg": tokens_neg[:min_len],
            "score_pos": scores_pos[:min_len],
            "score_neg": scores_neg[:min_len],
            "score_diff": diff_scores.tolist(),
            "matrix_pos": matrix_pos,
            "matrix_neg": matrix_neg,
            "text_pos": text_pos,
            "text_neg": text_neg
        }
        t1 = time.perf_counter()
        self.logger.info(f"Explanation time (attention/explain_pair): {t1 - t0:.3f}s")
        return result


    
    def visualize(self, *args, **kwargs):
         raise NotImplementedError("Use visualize_pair() for AttentionExplainer.")

    def visualize_pair(self, result, output_path="attention_dual.html"):
        t0 = time.perf_counter()    

        def fig_to_base64(fig):
            buf = BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            encoded = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            return encoded

        def token_color(score, max_score):
            if abs(score) < 0.01:
                return "background-color: #FFFFFF;"
            norm_score = (score + max_score) / (2 * max_score + 1e-8)
            r = int((1 - norm_score) * 255)
            g = int(norm_score * 255)
            b = 180
            return f"background-color: rgb({r}, {g}, {b});"

        def section_html(label, tokens, scores, matrix, text):
            max_score = max(map(abs, scores))
            html_tokens = "".join([
                f'<span style="{token_color(s, max_score)}; padding:2px;" title="{label}: {s:.4f}">{t}</span> '
                for t, s in zip(tokens, scores)
            ])

            # --- Bar Chart ---
            fig1, ax1 = plt.subplots(figsize=(12, 4))
            ax1.bar(tokens, scores, color='green' if label == 'Positive' else 'red')
            ax1.set_title(f"{label} Attention Score Distribution")
            ax1.tick_params(axis='x', labelrotation=45, labelsize=7)
            fig1.tight_layout()
            bar_img = fig_to_base64(fig1)

            # --- Word Cloud ---
            wc = WordCloud(background_color="white")
            wc.generate_from_frequencies({t: abs(s) for t, s in zip(tokens, scores)})
            wc_buf = BytesIO()
            wc.to_image().save(wc_buf, format='PNG')
            wc_base64 = base64.b64encode(wc_buf.getvalue()).decode("utf-8")

            # --- Score Heatmap ---
            fig2, ax2 = plt.subplots(figsize=(len(tokens) * 0.3, 2))
            sns.heatmap([scores], cmap="RdBu_r", xticklabels=tokens, yticklabels=[], ax=ax2)
            ax2.tick_params(axis='x', labelrotation=90, labelsize=7)
            fig2.tight_layout()
            heatmap_base64 = fig_to_base64(fig2)

            # --- Attention Matrix Heatmap ---
            matrix_size = len(tokens)
            figsize = (matrix_size * 0.3, matrix_size * 0.3)
            fig3, ax3 = plt.subplots(figsize=figsize)
            sns.heatmap(matrix, xticklabels=tokens, yticklabels=tokens, cmap="YlGnBu", square=True,
                        linewidths=0.3, linecolor='gray', ax=ax3)
            ax3.set_title(f"{label} Token-to-Token Matrix")
            ax3.tick_params(axis='x', labelrotation=90, labelsize=min(10, max(4, int(200 / matrix_size))))
            ax3.tick_params(axis='y', labelsize=min(10, max(4, int(200 / matrix_size))))
            matrix_base64 = fig_to_base64(fig3)

            return f"""
            <h2>{label} Input</h2>
            <pre>{text}</pre>
            <div>{html_tokens}</div>

            <h3>{label} Attention Bar Chart</h3>
            <img src='data:image/png;base64,{bar_img}'/>

            <h3>{label} Word Cloud</h3>
            <img src='data:image/png;base64,{wc_base64}'/>

            <h3>{label} Heatmap</h3>
            <img src='data:image/png;base64,{heatmap_base64}'/>

            <h3>{label} Token-to-Token Matrix</h3>
            <img src='data:image/png;base64,{matrix_base64}'/>
            """

        html = f"""
        <html><head><meta charset='utf-8'><style>
        body {{ font-family: Arial; padding: 20px; background-color: #f0f0f0; }}
        h1, h2, h3 {{ margin-top: 20px; }}
        span:hover {{ outline: 1px solid black; cursor: pointer; }}
        pre {{ background: #fff; padding: 10px; border: 1px solid #ccc; }}
        </style></head><body>

        <h1>🎯 Attention Explanation (Positive & Negative)</h1>

        {section_html("Positive", result['tokens_pos'], result['score_pos'], result['matrix_pos'], result['text_pos'])}
        <hr/>
        {section_html("Negative", result['tokens_neg'], result['score_neg'], result['matrix_neg'], result['text_neg'])}

        </body></html>
        """

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        t1 = time.perf_counter()
        self.logger.info(f"Saved attention dual view to {output_path} (render {t1 - t0:.3f}s)")
