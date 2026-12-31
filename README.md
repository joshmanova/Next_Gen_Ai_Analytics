# NextGen AI Analytics Platform — Employee Attrition Intelligence

An end-to-end employee attrition analytics workbench built in a single Jupyter Notebook combining Machine Learning, Deep Learning, Explainability, and Drift Monitoring.

## What's Inside
- **Tabular ML:** XGBoost classifier (with scikit-learn HistGradientBoosting fallback)
- **Deep Learning:** Compact PyTorch MLP (`n_features → 64 → 32 → 1`)
- **Explainability:** SHAP feature contributions (with native XGBoost / occlusion fallbacks)
- **Drift Monitoring:** PSI + KS / Chi-square tests comparing incoming batches against training data
- **Interactive UI:** `ipywidgets` dashboard (Predict, Batch & Drift, Model Benchmark tabs) — also compatible with `voila`

## How to Run
1. Install dependencies:
   ```bash
   pip install numpy pandas scipy matplotlib joblib scikit-learn xgboost torch shap ipywidgets
```
2. Open and run the notebook in JupyterLab:
   ```bash
   jupyter lab
   ```
3. *(Optional)* Launch as a web app:
   ```bash
   pip install voila
   voila nextgen_ai_analytics.ipynb
   ```

> **Note:** By default, the notebook generates a synthetic `sample_data.csv` for demonstration. Replace it with a real HR CSV matching the same column schema and set `RETRAIN = True` before drawing real-world conclusions.
