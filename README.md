# 🔮 GlowData-ML

Une démo de régression avec scikit-learn, une API Flask et un tableau de bord pour explorer les prédictions et les résidus. Le pipeline entraîne une forêt aléatoire sur le jeu de données pédagogique `load_diabetes`. Les entrées de la démo suivent l’échelle des variables du jeu de données.

## Démarrage

Dans un environnement virtuel Python, lancez les commandes depuis la racine du dépôt.

```bash
python -m pip install -r requirements.txt
python train_pipeline.py
flask --app app run
```

Ouvrez `http://127.0.0.1:5000` pour essayer le tableau de bord. L’entraînement génère le modèle et les métriques dans `models/`.

| Route | Résultat |
| --- | --- |
| `POST /api/predict` | Score prédit |
| `GET /api/model/metrics` | R², RMSE, MAE et importance des variables |
| `GET /api/visualizations/residuals` | Graphique des résidus en PNG |

## Tests

Après l’entraînement, exécutez `python -m unittest discover -s tests`. Le fichier [tests/test_api.py](tests/test_api.py) contient un exemple de requête complet.

[Licence MIT](LICENSE).
