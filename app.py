"""
GlowData-ML: Serveur Flask & API REST de Prédiction
Auteure: Youmah Saoudatou Traore
"""
import os
import json
import io
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string, send_file
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

# Chemins
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'pipeline.joblib')
METRICS_PATH = os.path.join(os.path.dirname(__file__), 'models', 'metrics.json')
SAMPLE_PATH = os.path.join(os.path.dirname(__file__), 'models', 'residuals_sample.csv')

model = None

def get_model():
    global model
    if model is None and os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    return model

FEATURES = [
    'Age', 'Gender_Index', 'BMI', 'BloodPressure', 'TotalCholesterol',
    'LDL_Cholesterol', 'HDL_Cholesterol', 'Serum_Ratio', 'Triglycerides', 'BloodSugar'
]

@app.route('/')
def home():
    """Interface web interactive pour tester l'API visuellement"""
    return render_template_string("""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
      <meta charset="UTF-8">
      <title>GlowData-ML 🔮 | Interactive AI Studio</title>
      <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&family=Playfair+Display:wght@600&display=swap" rel="stylesheet">
      <style>
        :root {
          --bg: #fff5f7;
          --card: #ffffff;
          --accent: #d8829d;
          --accent-hover: #c46b86;
          --text: #4a3e3d;
          --border: #ffd1dc;
        }
        body {
          font-family: 'Plus Jakarta Sans', sans-serif;
          background: linear-gradient(135deg, #fff5f7 0%, #fbe7ee 50%, #f4e3eb 100%);
          color: var(--text);
          margin: 0;
          padding: 40px 20px;
          display: flex;
          justify-content: center;
        }
        .container {
          max-width: 920px;
          width: 100%;
        }
        .header {
          text-align: center;
          margin-bottom: 30px;
        }
        .header h1 {
          font-family: 'Playfair Display', serif;
          color: var(--accent);
          font-size: 2.4rem;
          margin-bottom: 8px;
        }
        .grid {
          display: grid;
          grid-template-columns: 1.1fr 0.9fr;
          gap: 24px;
        }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
        .card {
          background: var(--card);
          padding: 26px;
          border-radius: 20px;
          border: 1px solid var(--border);
          box-shadow: 0 10px 30px rgba(216, 130, 157, 0.12);
        }
        .card h2 {
          font-family: 'Playfair Display', serif;
          font-size: 1.3rem;
          color: var(--accent);
          margin-top: 0;
          border-bottom: 2px dashed var(--border);
          padding-bottom: 10px;
        }
        .form-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 10px;
        }
        .form-group {
          margin-bottom: 8px;
        }
        label {
          display: block;
          font-size: 0.78rem;
          font-weight: 600;
          margin-bottom: 3px;
        }
        input {
          width: 100%;
          padding: 7px 10px;
          border: 1px solid var(--border);
          border-radius: 8px;
          box-sizing: border-box;
          font-family: inherit;
          font-size: 0.85rem;
        }
        button {
          background: var(--accent);
          color: white;
          border: none;
          padding: 12px 20px;
          border-radius: 25px;
          font-weight: 600;
          width: 100%;
          cursor: pointer;
          transition: transform 0.2s, background 0.2s;
          margin-top: 14px;
        }
        button:hover {
          background: var(--accent-hover);
          transform: translateY(-2px);
        }
        .result-box {
          margin-top: 18px;
          padding: 16px;
          background: #fff0f3;
          border-radius: 12px;
          border-left: 4px solid var(--accent);
          display: none;
        }
        .result-val {
          font-size: 1.6rem;
          font-weight: 700;
          color: var(--accent);
          margin-top: 4px;
        }
        .badge {
          display: inline-block;
          background: #fad2e1;
          color: #4a3e3d;
          padding: 3px 8px;
          border-radius: 10px;
          font-size: 0.75rem;
          font-weight: 600;
        }
      </style>
    </head>
    <body>
      <div class="container">
        <div class="header">
          <h1>🔮 GlowData-ML Studio</h1>
          <p>Plateforme d'analyse prédictive & Inférence en temps réel (Scikit-Learn + Flask) ✨</p>
        </div>
        <div class="grid">
          <div class="card">
            <h2>✨ Formulaire de Prédiction</h2>
            <form id="predForm">
              <div class="form-grid">
                <div class="form-group">
                  <label>Âge :</label>
                  <input type="number" step="0.01" id="Age" value="0.038" required>
                </div>
                <div class="form-group">
                  <label>Index Genre :</label>
                  <input type="number" step="0.01" id="Gender_Index" value="0.05" required>
                </div>
                <div class="form-group">
                  <label>IMC (BMI) :</label>
                  <input type="number" step="0.01" id="BMI" value="0.061" required>
                </div>
                <div class="form-group">
                  <label>Tension artérielle :</label>
                  <input type="number" step="0.01" id="BloodPressure" value="0.021" required>
                </div>
                <div class="form-group">
                  <label>Cholestérol Total :</label>
                  <input type="number" step="0.01" id="TotalCholesterol" value="-0.044" required>
                </div>
                <div class="form-group">
                  <label>LDL Cholestérol :</label>
                  <input type="number" step="0.01" id="LDL_Cholesterol" value="-0.034" required>
                </div>
                <div class="form-group">
                  <label>HDL Cholestérol :</label>
                  <input type="number" step="0.01" id="HDL_Cholesterol" value="-0.043" required>
                </div>
                <div class="form-group">
                  <label>Sérum Ratio :</label>
                  <input type="number" step="0.01" id="Serum_Ratio" value="-0.002" required>
                </div>
                <div class="form-group">
                  <label>Triglycérides :</label>
                  <input type="number" step="0.01" id="Triglycerides" value="0.019" required>
                </div>
                <div class="form-group">
                  <label>Glycémie :</label>
                  <input type="number" step="0.01" id="BloodSugar" value="-0.017" required>
                </div>
              </div>
              <button type="submit">Calculer l'Indice Prédictif ✨</button>
            </form>
            <div id="resultBox" class="result-box">
              <span>Indice Prédictif Estimé :</span>
              <div id="resultVal" class="result-val">-</div>
            </div>
          </div>
          <div class="card">
            <h2>📊 Suivi & Endpoints</h2>
            <p>API REST structurée et documentée pour vos intégrations :</p>
            <div style="margin: 15px 0;">
              <a href="/api/visualizations/residuals" target="_blank" style="text-decoration:none;">
                <button type="button" style="background:#a78bfa;">Visualiser le Graphique des Résidus 📈</button>
              </a>
            </div>
            <p><b>Endpoints actifs :</b></p>
            <ul>
              <li><span class="badge">POST</span> <code>/api/predict</code></li>
              <li><span class="badge">GET</span> <code>/api/model/metrics</code></li>
              <li><span class="badge">GET</span> <code>/api/visualizations/residuals</code></li>
            </ul>
          </div>
        </div>
      </div>
      <script>
        document.getElementById('predForm').addEventListener('submit', async (e) => {
          e.preventDefault();
          const fields = ['Age', 'Gender_Index', 'BMI', 'BloodPressure', 'TotalCholesterol', 'LDL_Cholesterol', 'HDL_Cholesterol', 'Serum_Ratio', 'Triglycerides', 'BloodSugar'];
          const payload = {};
          fields.forEach(f => payload[f] = parseFloat(document.getElementById(f).value));

          try {
            const res = await fetch('/api/predict', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.prediction_formatted) {
              document.getElementById('resultVal').textContent = data.prediction_formatted;
              document.getElementById('resultBox').style.display = 'block';
            }
          } catch(err) {
            alert('Erreur lors de la prédiction');
          }
        });
      </script>
    </body>
    </html>
    """)

@app.route('/api/predict', methods=['POST'])
def predict():
    """Effectue l'inférence en temps réel"""
    loaded_model = get_model()
    if not loaded_model:
        return jsonify({"error": "Modèle non entraîné. Exécutez 'python train_pipeline.py'."}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "Aucune donnée fournie (attendu: JSON)"}), 400

    try:
        row = [float(data[f]) for f in FEATURES]
    except KeyError as e:
        return jsonify({"error": f"Caractéristique manquante : {str(e)}", "required": FEATURES}), 400
    except ValueError:
        return jsonify({"error": "Toutes les caractéristiques doivent être des nombres."}), 400

    df_input = pd.DataFrame([row], columns=FEATURES)
    pred = loaded_model.predict(df_input)[0]

    return jsonify({
        "status": "success",
        "predicted_score": round(float(pred), 2),
        "prediction_formatted": f"{round(float(pred), 2)} pts"
    })

@app.route('/api/model/metrics', methods=['GET'])
def metrics():
    """Renvoie les métriques statistiques de performance"""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return jsonify(data)
    return jsonify({"error": "Métriques non disponibles"}), 404

@app.route('/api/visualizations/residuals', methods=['GET'])
def plot_residuals():
    """Génère un graphique esthétique des résidus en PNG (palette rose pastel chic)"""
    if not os.path.exists(SAMPLE_PATH):
        return jsonify({"error": "Données résiduelles non trouvées"}), 404

    df = pd.read_csv(SAMPLE_PATH)
    residuals = df['y_true'] - df['y_pred']

    plt.figure(figsize=(8, 5), facecolor='#fff5f7')
    ax = plt.axes()
    ax.set_facecolor('#ffffff')

    plt.scatter(df['y_pred'], residuals, color='#d8829d', alpha=0.7, edgecolors='#b45d7a', s=55, label='Résidus')
    plt.axhline(0, color='#826c71', linestyle='--', linewidth=1.5, label='Zéro Résidu')

    plt.title('🔮 GlowData-ML : Distribution des Résidus', fontsize=13, fontweight='bold', color='#4a3e3d', pad=12)
    plt.xlabel('Valeurs Prédites', fontsize=10, color='#4a3e3d')
    plt.ylabel('Résidus (y_réel - y_prédit)', fontsize=10, color='#4a3e3d')
    plt.grid(True, linestyle=':', alpha=0.5, color='#ffd1dc')
    plt.legend(frameon=True, facecolor='#fff5f7', edgecolor='#ffd1dc')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    plt.close()
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
