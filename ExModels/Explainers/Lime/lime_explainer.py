"""
@author: @BatuhanGQskt
@date: 2025-05-17
@version: 0.1.0
@description:
    This class is a wrapper for the LIME library.
    It is used to explain the predictions of a machine learning model.
    For our case, it will be used for NLP models.

@updated: 2025-05-17
@updated_by: @BatuhanGQskt
@updated_version: 0.1.1
@updated_description:
    - Added a description of the class.

Documentation:
- This document is a guide to using the LIME library to explain the predictions of a machine learning model.
- https://lime-ml.readthedocs.io/en/latest/
"""
import time
from lime.lime_text import LimeTextExplainer
from lime.explanation import Explanation
from ExModels.Explainers.explainer_abstraction import Explainer
from ExModels.Visualizer.text_explanation_visualizer import save_text_explanation_plot
from ..types import LimeExplainerConfig

class LimeExplainer(Explainer):
    def __init__(self, model, tokenizer=None, log_level='INFO', log_to_file=False, **kwargs: LimeExplainerConfig):
        super().__init__(model, kwargs, tokenizer=tokenizer, log_level=log_level, log_to_file=log_to_file)
        self.explained: Explanation | None = None

    def _setup(self, kwargs: LimeExplainerConfig):
        if self.model is None:
            self.logger.error("Model is not provided")
            raise ValueError("Model is not provided")
        
        kernel_width = kwargs.get('kernel_width',25) # default value for kernel width in the LIME library
        class_names = kwargs.get('class_names', ["similar"])
        kernel = kwargs.get('kernel', None)
        verbose = kwargs.get('verbose', False)
        feature_selection = kwargs.get('feature_selection', 'auto')
        bow = kwargs.get('bow', True)
        mask_string = kwargs.get('mask_string', None)
        random_state = kwargs.get('random_state', None)
        char_level = kwargs.get('char_level', False)
        split_expression = kwargs.get('split_expression', r'\W+')

        self.num_features = kwargs.get('num_features', 10)
        self.num_samples = kwargs.get('num_samples', 5000)
        self.logger.info(f"{self.num_samples} samples will be used to explain {self.num_features} features")

        t_start = time.perf_counter()
        self.explainer = LimeTextExplainer(
            kernel_width=kernel_width,
            kernel=kernel,
            verbose=verbose,
            feature_selection=feature_selection,
            split_expression=split_expression,
            class_names=class_names,
            bow=bow,
            mask_string=mask_string,
            random_state=random_state,
            char_level=char_level
        )
        t_final = time.perf_counter()
        self.logger.info(f"Explainer build time: {t_final - t_start:.6f}s")

    def tokenize_data(self, data, **kwargs):
        self.logger.info(f"There is no need to tokenize data for LIME")
        return data

    def explain(self, data, labels=[0], **kwargs):
        t_start = time.perf_counter()
        self.explained = self.explainer.explain_instance(
            data, 
            self.model, 
            labels,
            num_features=self.num_features,
            num_samples=self.num_samples)
        t_final = time.perf_counter()
        self.logger.info(f"Explanation time: {t_final - t_start:.3f}s")
        return self.explained

    def visualize(self, explanations: Explanation | None = None, label=0, **kwargs):
        if explanations is not None:
            self.explained = explanations

        if self.explained is None:
            self.logger.error("No explanations found")
            raise ValueError("No explanations found")
        else:
            self.logger.info(f"Visualizing explanations: {self.explained}")
            return self.explained.as_pyplot_figure(label=label)
    
    def visualize(self, explanations: Explanation, output_path="lime_exp.html", title=None):

        return save_text_explanation_plot(explanations, output_path, title, explanation_type="lime")

