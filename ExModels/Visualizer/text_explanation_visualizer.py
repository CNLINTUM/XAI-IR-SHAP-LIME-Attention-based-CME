from pathlib import Path
import shap

def save_text_explanation_plot(explanation, output_path: str, title: str, explanation_type: str):
    """
    Save text-based explanation visualization (SHAP, LIME, etc.)
    Parameters:
    - explanation: The explanation object returned by the explainer
    - output_path: Path to save the explanation as html, if None returns html string
    - title: Custom title for the plots (Optional)
    - explanation_type: 'shap', 'lime' or others
    """

    if explanation_type.lower() == "shap":
        # SHAP text visualization
        html_str = shap.plots.text(explanation[:], display=False)
        if title is not None:
            html_str = f"<h3>{title}</h3>" + f"{html_str}"
        if output_path is None:
            return html_str
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_str)
            return None

    elif explanation_type.lower() == "lime":
        # LIME usually returns explanation.as_html()
        html_str = explanation.as_html()
        if title is not None:
            html_str = f"<h3>{title}</h3>" + html_str + "<br><hr>"
        if output_path is None:
            return html_str
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_str)

    else:
        raise ValueError(f"Unsupported explanation type: {explanation_type}")

    print(f"✅ Explanation saved to {Path(output_path).resolve()}")