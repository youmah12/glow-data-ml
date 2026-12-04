"""
GlowData-ML: Pipeline d'entraînement et d'évaluation Machine Learning.
Auteure: Youmah Saoudatou Traore
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

def train_and_export():
    print("🌸 Chargement des données d'analyse clinique et bien-être...")
    data = load_diabetes(as_frame=True)
    X = data.data
    y = data.target

    # Renommer les colonnes avec des noms clairs et explicites
    feature_mapping = {
        'age': 'Age',
        'sex': 'Gender_Index',
        'bmi': 'BMI',
        'bp': 'BloodPressure',
        's1': 'TotalCholesterol',
        's2': 'LDL_Cholesterol',
        's3': 'HDL_Cholesterol',
        's4': 'Serum_Ratio',
        's5': 'Triglycerides',
        's6': 'BloodSugar'
    }
    X = X.rename(columns=feature_mapping)

    # Séparation train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("✨ Construction du pipeline Scikit-Learn...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42))
    ])

    print("🧠 Entraînement du modèle Random Forest...")
    pipeline.fit(X_train, y_train)

    print("📊 Évaluation des métriques...")
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"✅ R² Score : {r2:.4f}")
    print(f"✅ RMSE     : {rmse:.4f}")
    print(f"✅ MAE      : {mae:.4f}")

    # Récupérer l'importance des variables
    feature_importances = pipeline.named_steps['regressor'].feature_importances_
    importance_dict = {feat: round(float(imp), 4) for feat, imp in zip(X.columns, feature_importances)}
    importance_dict = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

    os.makedirs('models', exist_ok=True)

    # Sauvegarder le modèle
    joblib.dump(pipeline, 'models/pipeline.joblib')

    # Sauvegarder les métriques
    metrics = {
        "model_name": "RandomForestRegressor_Biomarkers",
        "r2_score": round(float(r2), 4),
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "test_samples": len(y_test),
        "feature_names": list(X.columns),
        "feature_importances": importance_dict
    }

    with open('models/metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)

    # Sauvegarder un extrait test pour la génération du graphique des résidus
    sample_df = pd.DataFrame({
        'y_true': y_test.values,
        'y_pred': y_pred
    })
    sample_df.to_csv('models/residuals_sample.csv', index=False)

    print("🎉 Pipeline et métriques sauvegardés dans ./models/")

if __name__ == '__main__':
    train_and_export()
