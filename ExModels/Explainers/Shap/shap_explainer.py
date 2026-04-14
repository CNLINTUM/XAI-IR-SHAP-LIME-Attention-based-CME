"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This class is a wrapper for the SHAP library.
    It is used to explain the predictions of a machine learning model.
    For our case, it will be used for NLP models.

@updated: 2025-05-17
@updated_by: @BatuhanGQskt
@updated_version: 0.1.1
@updated_description:
    - Added a description of the class.

Documentation:
- This document is a guide to using the SHAP library to explain the predictions of a machine learning model.
- https://shap.readthedocs.io/en/latest/
"""

import time
import shap
from shap import links
from shap.maskers import Text
from ExModels.Visualizer.text_explanation_visualizer import save_text_explanation_plot
from ExModels.Explainers.explainer_abstraction import Explainer
from ..types import ShapExplainerConfig

class ShapExplainer(Explainer):
    def __init__(self, model, tokenizer=None, log_level='INFO', log_to_file=False, **kwargs : ShapExplainerConfig):
        super().__init__(model, kwargs, tokenizer=tokenizer, log_level=log_level, log_to_file=log_to_file)

    def _setup(self, kwargs: ShapExplainerConfig):
        if self.model is None:
            self.logger.error("Model is not provided")
            raise ValueError("Model is not provided")
        
        tokenizer_fn = self.tokenizer
        masker = kwargs.get("masker", Text(tokenizer_fn))
        link = kwargs.get('link', links.identity)
        algorithm = kwargs.get('algorithm', 'auto')
        output_names = kwargs.get('output_names', None)
        feature_names = kwargs.get('feature_names', None)
        linearize_link = kwargs.get('linearize_link', True)
        seed = kwargs.get('seed', None)

        t_start = time.perf_counter()
        self.explainer = shap.Explainer(
            model=self.model,
            masker=masker,
            link=link,
            algorithm=algorithm,
            output_names=output_names,
            feature_names=feature_names,
            linearize_link=linearize_link,
            seed=seed
        )
        t_final = time.perf_counter()
        self.logger.info(f"Explainer build time: {t_final - t_start:.6f}s")

    def tokenize_data(self, data, **kwargs):
        # Custom tokenizer example: https://shap.readthedocs.io/en/latest/example_notebooks/text_examples/sentiment_analysis/Using%20custom%20functions%20and%20tokenizers.html
        if self.tokenizer is not None:
            return self.tokenizer.tokenize(data)
        else:
            self.logger.error("Tokenizer is not provided")
            raise ValueError("Tokenizer is not provided")

    def explain(self, data, **kwargs):
        t_start = time.perf_counter()
        self.explainer.model = self.model
        explanations = self.explainer(data)
        t_final = time.perf_counter()
        self.logger.info(f"Explanation time: {t_final - t_start:.3f}s")
        return explanations

    def visualize(self, shap_values, output_path="shap_exp.html", title=None):
        return save_text_explanation_plot(shap_values, output_path, title, explanation_type="shap")