"""
Tests unitaires pour l'API GlowData-ML (unittest standard)
"""
import unittest
import json
from app import app

class TestGlowDataAPI(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_page(self):
        """Vérifie que la page d'accueil HTML se charge bien"""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"GlowData-ML", response.data)

    def test_missing_payload_predict(self):
        """Vérifie le code 400 si aucun body n'est envoyé"""
        response = self.client.post('/api/predict', json={})
        self.assertEqual(response.status_code, 400)

    def test_metrics_endpoint(self):
        """Vérifie le retour des métriques du modèle"""
        response = self.client.get('/api/model/metrics')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("r2_score", data)
        self.assertIn("rmse", data)

    def test_predict_endpoint_success(self):
        """Vérifie une prédiction valide"""
        payload = {
            'Age': 0.038,
            'Gender_Index': 0.05,
            'BMI': 0.061,
            'BloodPressure': 0.021,
            'TotalCholesterol': -0.044,
            'LDL_Cholesterol': -0.034,
            'HDL_Cholesterol': -0.043,
            'Serum_Ratio': -0.002,
            'Triglycerides': 0.019,
            'BloodSugar': -0.017
        }
        response = self.client.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data.get("status"), "success")
        self.assertIn("predicted_score", data)

if __name__ == '__main__':
    unittest.main()
