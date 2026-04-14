from typing import Any, Optional, TypedDict, Union
from shap import links

class LimeExplainerConfig(TypedDict):
    model: Any
    class_names: list[str]
    kernel_width: Optional[float]
    kernel: Optional[str]
    verbose: Optional[bool]
    feature_selection: Optional[str]
    split_expression: Optional[str]
    bow: Optional[bool]
    mask_string: Optional[str]
    random_state: Optional[int]
    char_level: Optional[bool]

class ShapExplainerConfig(TypedDict):
    model: Any
    masker: Optional[Any]
    link: Optional[Union[links.identity, links.logit, links.identity.inverse, links.logit.inverse]]
    algorithm: Optional[str]
    output_names: Optional[list[str]]
    feature_names: Optional[list[str]]
    linearize_link: Optional[bool]
    seed: Optional[int]

class AttentionExplainerConfig(TypedDict, total=False):
    layer: Optional[int]  # Which layer of attention to use
    head: Optional[int]   # Optional: attention head (if multi-head support needed)
    normalize: Optional[bool]  # Whether to normalize attention scores