import shap
import pandas as pd

def get_explanation(model, X):
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    # Return feature importance values
    return shap_values.values[0]