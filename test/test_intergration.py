import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../model')))

import os
import time
import unittest
import numpy as np
from datetime import datetime

from app.xgb_model import XgbModel
from app.data_processor import DataProcessor
from app.db_manager_dict import DatabaseManagerDict


class TestIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up resources before any tests run."""
        cls.db = DatabaseManagerDict()
        cls.dp = DataProcessor()
        cls.model_path = "model/xgb.json"

        if not os.path.exists(cls.model_path):
            raise ValueError(f"Model file {cls.model_path} does not exist!")

        cls.model = XgbModel(cls.model_path)

    @classmethod
    def tearDownClass(cls):
        """Clean up after all tests have run."""
        cls.db.close()

    def test_pipeline_single_patient(self):
        """Test a single patient data insertion, processing, and prediction."""

        # Insert a new patient
        mrn = 9999999
        birthday = datetime(1990, 5, 20)
        sex = 1
        self.db.insert_patient(mrn, birthday, sex)

        # Insert a test result
        test_time = datetime(2024, 1, 1, 12, 0, 0)
        test_result = 5.2
        self.db.insert_test_result(mrn, test_time, test_result)

        # Retrieve patient data
        patient_data = self.db.get_patient_data(mrn)
        self.assertIsNotNone(patient_data)
        self.assertEqual(patient_data["birthday"], birthday)
        self.assertEqual(patient_data["sex"], sex)
        self.assertEqual(len(patient_data["tests"]), 1)
        self.assertEqual(patient_data["tests"][0], (test_time, test_result))

        # Process data and predict AKI
        x_features = self.dp.generate_feature_from_dict(patient_data, (test_time, test_result))
        y_pred_prob = self.model.predict(x_features)
        y_pred = y_pred_prob[0] > 0.5

        self.assertIsInstance(y_pred_prob[0], np.float32)
        print(f"Prediction Probability for AKI: {y_pred_prob[0]:.4f}, Predicted AKI: {y_pred}")

    def test_pipeline_10000_patients(self):
        """Test the performance of inserting and querying 10,000 patients."""
        num_patients = 10000

        start_time = time.time()

        for i in range(num_patients):
            self.db.insert_patient(i, datetime(1980, 1, 1), i % 2)
            self.db.insert_test_result(i, datetime(2024, 1, 1, 12, 0, 0), 5.0)

        insert_time = time.time() - start_time
        print(f"\nTime taken for inserting 10,000 patients: {insert_time:.2f} seconds")
        self.assertTrue(insert_time < 60, "Insertion took too long!")

        # Query all patients
        start_time = time.time()

        for i in range(num_patients):
            _ = self.db.get_patient_data(i)

        query_time = time.time() - start_time
        print(f"Time taken for querying 10,000 patients: {query_time:.2f} seconds")
        self.assertTrue(query_time < 60, "Querying took too long!")

    def test_prediction_multiple_patients(self):
        """Test processing and prediction for multiple patients."""
        num_patients = 1000

        for i in range(num_patients):
            self.db.insert_patient(i, datetime(1980, 1, 1), i % 2)
            self.db.insert_test_result(i, datetime(2024, 1, 1, 12, 0, 0), 4.5 + (i % 3))

        start_time = time.time()

        for i in range(num_patients):
            patient_data = self.db.get_patient_data(i)
            latest_data = (datetime(2024, 1, 1, 12, 0, 0), patient_data["tests"][-1][1])
            x_features = self.dp.generate_feature_from_dict(patient_data, latest_data)
            y_pred_prob = self.model.predict(x_features)
            y_pred = y_pred_prob[0] > 0.5

        prediction_time = time.time() - start_time
        print(f"Time taken for predicting 1,000 patients: {prediction_time:.2f} seconds")
        self.assertTrue(prediction_time < 60, "Prediction took too long!")


if __name__ == "__main__":
    unittest.main()
