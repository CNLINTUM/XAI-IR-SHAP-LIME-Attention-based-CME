
"""
@author: Penglin
@date: 2025-08-09
@version: 0.4.0
@file: cme_explainer.py
@description: Causal Mediation Explanation (CME) with real token masking + multi-plot visualization
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import csv
import os
import matplotlib
matplotlib.use('Agg')
import time
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from jinja2 import Template
from io import BytesIO
import base64
from ..explainer_abstraction import Explainer
from ..Attention.attention_explainer import AttentionExplainer

class CausalMediationExplainer(Explainer):
    def _setup(self, kwargs):
        self.layer = kwargs.get("layer", -1)
        self.head = kwargs.get("head", None)
        self.normalize = kwargs.get("normalize", True)

        self.attn_explainer = AttentionExplainer(
            model=self.model,
            tokenizer=self.tokenizer,
            kwargs=kwargs,
            log_level="DEBUG",
            log_to_file=True
        )

    def tokenize_data(self, data, **kwargs):
        if self.tokenizer:
            return self.tokenizer(data, return_tensors="pt", padding=True, truncation=True)
        return data

    def _mask_token(self, input_ids, mask_index, mask_token_id):
        masked = input_ids.clone()
        masked[0, mask_index] = mask_token_id
        return masked

    def _get_score(self, inputs):
        with torch.no_grad():
            outputs = self.model.model(**inputs)
            score = outputs.logits[0].item()  # scalar score
            return score


    def explain(self, input_text_pos, input_text_neg, label=None):
        t0 = time.perf_counter()

        def get_cme_scores(input_text):
            attn_explanation, token_matrix = self.attn_explainer.explain(input_text)
            tokens, attn_scores = zip(*attn_explanation)

            inputs = self.tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            orig_score = self._get_score(inputs)

            mask_token_id = self.tokenizer.mask_token_id
            input_ids = inputs["input_ids"].clone()

            cme_scores = []
            for i, (token, attn) in enumerate(zip(tokens, attn_scores)):
                if token in ["[CLS]", "[SEP]"]:
                    cme_scores.append(0.0)
                    continue

                masked_ids = input_ids.clone()
                masked_ids[0, i] = mask_token_id
                masked_inputs = inputs.copy()
                masked_inputs["input_ids"] = masked_ids
                masked_score = self._get_score(masked_inputs)

                delta = orig_score - masked_score
                cme_scores.append(attn * delta)

            return list(tokens), cme_scores, token_matrix

        tokens_pos, cme_scores_pos, token_matrix = get_cme_scores(input_text_pos)
        tokens_neg, cme_scores_neg, _ = get_cme_scores(input_text_neg)

        min_len = min(len(tokens_pos), len(tokens_neg))
        tokens_pos = tokens_pos[:min_len]
        tokens_neg = tokens_neg[:min_len]
        cme_scores_pos = cme_scores_pos[:min_len]
        cme_scores_neg = cme_scores_neg[:min_len]
        if token_matrix is not None:
            token_matrix = token_matrix[:min_len, :min_len]

        score_diff = [p - n for p, n in zip(cme_scores_pos, cme_scores_neg)]

        result = {
            "tokens": tokens_pos,
            "tokens_pos": tokens_pos,
            "tokens_neg": tokens_neg,
            "cme_pos": cme_scores_pos,
            "cme_neg": cme_scores_neg,
            "score_diff": score_diff,
            "token_matrix": token_matrix.tolist() if token_matrix is not None else None,
            "text_pos": input_text_pos,
            "text_neg": input_text_neg
        }

        t1 = time.perf_counter()
        self.logger.info(f"Explanation time (cme/explain): {t1 - t0:.3f}s")
        return result


    def visualize(self, result, query="", output_path="cme_output.html"):
        t0 = time.perf_counter()

        def fig_to_base64(fig):
            buf = BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            encoded = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            return encoded

        def get_token_color(score, max_score, mode="diff"):
            if abs(score) < 0.01:
                return "background-color: #FFFFFF;"
            norm_score = (score + max_score) / (2 * max_score + 1e-8)
            if mode == "pos":
                r = int((1 - norm_score) * 80)
                g = int(norm_score * 180 + 50)
                b = 220
            elif mode == "neg":
                r = int(norm_score * 200 + 30)
                g = int((1 - norm_score) * 90)
                b = int(norm_score * 200)
            else:
                r = int((1 - norm_score) * 255)
                g = int(norm_score * 140)
                b = int(norm_score * 220)
            return f"background-color: rgb({r}, {g}, {b});"

        def render_one(tokens, scores_pos, scores_neg, tag):
            diff = scores_pos - scores_neg
            abs_diff = np.abs(diff)
            max_score = np.max(np.abs(np.concatenate([scores_pos, scores_neg, diff])))

            html_tokens_pos = "".join([
                f'<span style="{get_token_color(s, max_score, "pos")}; padding:2px;" title="Pos: {s:.4f}">{t}</span> '
                for t, s in zip(tokens, scores_pos)
            ])
            html_tokens_neg = "".join([
                f'<span style="{get_token_color(s, max_score, "neg")}; padding:2px;" title="Neg: {s:.4f}">{t}</span> '
                for t, s in zip(tokens, scores_neg)
            ])
            html_tokens_diff = "".join([
                f'<span style="{get_token_color(s, max_score, "diff")}; padding:2px;" title="Diff: {s:.4f}">{t}</span> '
                for t, s in zip(tokens, diff)
            ])

            # Plotting
            fig1, ax1 = plt.subplots(figsize=(10, 8))
            ax1.barh(tokens, diff, color='purple')
            ax1.set_title(f"{tag} - CME Contribution Difference")
            ax1.tick_params(axis='y', labelsize=6)
            fig1.tight_layout()
            img1 = fig_to_base64(fig1)

            fig2, ax2 = plt.subplots(figsize=(12, 4))
            x = np.arange(len(tokens))
            ax2.bar(x - 0.2, scores_pos, width=0.4, label='Positive', color='green')
            ax2.bar(x + 0.2, scores_neg, width=0.4, label='Negative', color='red')
            ax2.set_xticks(x)
            ax2.set_xticklabels(tokens, rotation=90, ha='center', fontsize=6)
            ax2.legend()
            ax2.set_title(f"{tag} - Word Contributions: Positive vs Negative")
            fig2.tight_layout()
            img2 = fig_to_base64(fig2)

            fig3, ax3 = plt.subplots(figsize=(8, 4))
            topk = 10
            top_idx = np.argsort(abs_diff)[-topk:]
            sns.barplot(x=tokens[top_idx], y=abs_diff[top_idx], ax=ax3, color='blue')
            ax3.set_title(f"{tag} - Top Words Distinguishing")
            fig3.tight_layout()
            img3 = fig_to_base64(fig3)

            fig4, ax4 = plt.subplots(figsize=(8, 8))
            norm = Normalize(vmin=diff.min(), vmax=diff.max())
            cmap = cm.get_cmap("RdYlGn")
            sc = ax4.scatter(scores_pos, scores_neg, c=diff, cmap=cmap, s=60, alpha=0.8, edgecolors='k')
            for i in np.argsort(abs_diff)[-topk:]:
                ax4.text(scores_pos[i] + 0.002, scores_neg[i] + 0.002, tokens[i], fontsize=8)
            lim = max(scores_pos.max(), scores_neg.max()) * 1.1
            ax4.plot([0, lim], [0, lim], linestyle='--', color='gray')
            ax4.set_xlim(0, lim)
            ax4.set_ylim(0, lim)
            ax4.set_xlabel("Positive Contribution")
            ax4.set_ylabel("Negative Contribution")
            ax4.set_title(f"{tag} - Contribution Relationship")
            fig4.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax4, label="Difference Score")
            fig4.tight_layout()
            img4 = fig_to_base64(fig4)

            return html_tokens_pos, html_tokens_neg, html_tokens_diff, img1, img2, img3, img4

        html_pos, html_neg, html_diff, img1, img2, img3, img4 = render_one(
            np.array(result["tokens_pos"]),
            np.array(result["cme_pos"]),
            np.array(result["cme_neg"]),
            tag="From Positive Sentence"
        )

        html_pos2, html_neg2, html_diff2, img1b, img2b, img3b, img4b = render_one(
            np.array(result["tokens_neg"]),
            np.array(result["cme_neg"]),
            np.array(result["cme_pos"]),
            tag="From Negative Sentence"
        )

        html = f"""
        <html>
        <head><meta charset='utf-8'><style>
        body {{ font-family: Arial; padding: 40px; background-color: #f5f5f5; }}
        h2 {{ margin-top: 40px; }}
        .img-container {{ margin-bottom: 40px; }}
        span:hover {{ outline: 1px solid black; cursor: pointer; }}
        pre {{ background: #fff; padding: 10px; border: 1px solid #ccc; }}
        </style></head>
        <body>
            <h1>🔬 Causal Mediation Explanation</h1>
            <p><b>Query:</b> {query}</p>

            <h2>0. Input Passages</h2>
            <h3>🟢 Positive</h3>
            <pre>{result.get("text_pos", "")}</pre>
            <h3>🔴 Negative</h3>
            <pre>{result.get("text_neg", "")}</pre>

            <h2>1. Token Highlights from Positive Sentence</h2>
            <h3>🟢 Positive Token Sequence</h3>
            {html_pos}
            <h3>🔴 Negative Token Sequence</h3>
            {html_neg}
            <h3>🟣 Difference (Pos - Neg)</h3>
            {html_diff}

            <div class='img-container'><h2>2. Contribution Difference</h2><img src="data:image/png;base64,{img1}"/></div>
            <div class='img-container'><h2>3. Positive vs Negative Contributions</h2><img src="data:image/png;base64,{img2}"/></div>
            <div class='img-container'><h2>4. Top Words Distinguishing</h2><img src="data:image/png;base64,{img3}"/></div>
            <div class='img-container'><h2>5. Contribution Relationship</h2><img src="data:image/png;base64,{img4}"/></div>

            <h2>1. Token Highlights from Negative Sentence</h2>
            <h3>🔴 Negative Token Sequence</h3>
            {html_pos2}
            <h3>🟢 Positive Token Sequence</h3>
            {html_neg2}
            <h3>🟣 Difference (Neg - Pos)</h3>
            {html_diff2}

            <div class='img-container'><h2>2. Contribution Difference</h2><img src="data:image/png;base64,{img1b}"/></div>
            <div class='img-container'><h2>3. Positive vs Negative Contributions</h2><img src="data:image/png;base64,{img2b}"/></div>
            <div class='img-container'><h2>4. Top Words Distinguishing</h2><img src="data:image/png;base64,{img3b}"/></div>
            <div class='img-container'><h2>5. Contribution Relationship</h2><img src="data:image/png;base64,{img4b}"/></div>

        </body>
        </html>
        """

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        t1 = time.perf_counter()
        self.logger.info(f"Saved CME visual to {output_path} (render {t1 - t0:.3f}s)")