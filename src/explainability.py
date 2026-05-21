import numpy as np
import pandas as pd


def get_feature_importance(model, feature_cols: list) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        importance = np.zeros(len(feature_cols))

    return pd.DataFrame(
        {
            "Feature": feature_cols,
            "Importance": importance,
        }
    ).sort_values("Importance", ascending=False)


def get_shap_explanation(model, X_sample: pd.DataFrame, feature_cols: list):
    try:
        import shap

        explainer = shap.Explainer(model)
        shap_values = explainer(X_sample)
        mean_abs = np.abs(shap_values.values).mean(axis=0)

        shap_df = pd.DataFrame(
            {
                "Feature": feature_cols,
                "MeanAbsoluteSHAP": mean_abs,
            }
        ).sort_values("MeanAbsoluteSHAP", ascending=False)

        return shap_df, "SHAP"

    except Exception:
        return get_feature_importance(model, feature_cols), "Feature Importance fallback"
