import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import unittest
import tempfile
import numpy as np
import xgboost as xgb
from app.xgb_model import XgbModel

class TestXgbModel(unittest.TestCase):
    
    def setUp(self):
        """ Set up mock data and XgbModel instance for testing. """
        np.random.seed(42)
        self.X_train = np.random.rand(100, 10)  # 100 samples, 10 features
        self.y_train = (np.random.rand(100) > 0.5).astype(int)  # Binary labels
        self.X_val = np.random.rand(20, 10)
        self.y_val = (np.random.rand(20) > 0.5).astype(int)
        self.X_test = np.random.rand(10, 10)
        self.xgb_model = XgbModel()

    def test_load_save_model(self):
        """ Test the functionality of loading and saving models. """
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = os.path.join(tmpdir, "test_model.json")

            # Mock training data
            X_train = np.random.rand(50, 5)
            y_train = (np.random.rand(50) > 0.5).astype(int)
            dtrain = xgb.DMatrix(X_train, label=y_train)

            # Train and save the model
            params = {"objective": "binary:logistic", "eval_metric": "logloss"}
            self.xgb_model.model = xgb.train(params, dtrain, num_boost_round=10)
            self.xgb_model.save_model(model_file)

            # Assert the model file exists
            self.assertTrue(os.path.exists(model_file), "Model file was not saved correctly.")

            # Load the model back and check if it loads without errors
            self.xgb_model.load_model(model_file)
            self.assertIsNotNone(self.xgb_model.model, "Model was not loaded correctly.")

    def test_train(self):
        """ Test the train method of the XgbModel class. """
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "eta": 0.1,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }

        # Train the model
        self.xgb_model.train(params, self.X_train, self.y_train, self.X_val, self.y_val, epoch=50, early_stopping=10)

        # Ensure the model is not None after training
        self.assertIsNotNone(self.xgb_model.model, "Model training failed.")

    def test_real_data_model_performance(self):
        """ Test the model performance on real data. """
        training_data_path = './data/training.csv'
        testing_data_path = './data/test.csv'

        F3_THRESHOLD = 0.75         # Minimum acceptable F3 score
        ACCURACY_THRESHOLD = 0.85   # Minimum acceptable accuracy

        self.assertTrue(os.path.exists(training_data_path), f"Training data file {training_data_path} does not exist.")
        self.assertTrue(os.path.exists(testing_data_path), f"Testing data file {testing_data_path} does not exist.")

        from app.data_processor import DataProcessor
        data_processor = DataProcessor()
        X_train, y_train = data_processor.pipeline_from_csv(training_data_path)
        X_test, y_test = data_processor.pipeline_from_csv(testing_data_path)

        XGB_PARAMS = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'eta': 0.1,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'seed': 42
        }

        self.xgb_model.train(XGB_PARAMS, X_train, y_train, epoch=100, early_stopping=10)
        metrics = self.xgb_model.evaluate(X_test, y_test, verbose=False)

        f3_score = metrics['f3_score']
        accuracy = metrics['accuracy']

        print(f"F3 Score: {f3_score}")
        print(f"Accuracy: {accuracy}")

        self.assertGreaterEqual(f3_score, F3_THRESHOLD, f"F3 score {f3_score} does not meet the threshold of {F3_THRESHOLD}.")
        self.assertGreaterEqual(accuracy, ACCURACY_THRESHOLD, f"Accuracy {accuracy} does not meet the threshold of {ACCURACY_THRESHOLD}.")

if __name__ == '__main__':
    unittest.main()
