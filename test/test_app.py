import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
os.chdir('../')

import csv
import unittest
import pandas as pd
from sklearn.metrics import accuracy_score, fbeta_score

from app import APP


class TestAPP(unittest.TestCase):
    """Test the main APP"""
    def setUp(self):
        self.version = 'cw5_sql'
        self.aki_result_folder = f"./test/aki_result/"


    def test_f3_score(self):
        """Test app's performance: f3 score > 0.8"""
        try:    # Try to run the APP to generate result csv
            y_pred_file_path = os.path.join(self.aki_result_folder, f'y_pred-{self.version}.csv')
            if not os.path.exists(y_pred_file_path):
                app = APP()
                y_pred_file = open(f'./test/aki_result/y_pred-{self.version}.csv', 'w')
                app.run(y_pred_file)
                y_pred_file.close()
        except Exception as e:
            print(e)
        
        aki_file_path = os.path.join(self.aki_result_folder, 'aki.csv')
        if not os.path.exists(aki_file_path) or not os.path.exists(y_pred_file_path):
            raise ValueError('-Missing files.')

        true_data = pd.read_csv(aki_file_path)      # Columns: mrn, date
        pred_data = pd.read_csv(y_pred_file_path)   # Columns: mrn, date, result, y_pred, aki (True/False)

        # If (mrn, date) exists in true data, then aki should be True, else False
        true_set = set(zip(true_data['mrn'], true_data['date']))
        pred_data['ground_truth'] = pred_data.apply(lambda row: (row['mrn'], row['date']) in true_set, axis=1)

        # Extract true labels and predictions
        y_true = pred_data['ground_truth']
        y_pred = pred_data['aki']

        accuracy_threshold = 0.8
        f3_threshold = 0.8
        accuracy = accuracy_score(y_true, y_pred)
        f3_score = fbeta_score(y_true, y_pred, beta=3)
        print(f"f3 score: {f3_score:.5f}, accuracy: {accuracy:.5f}")

        # Assertions to check if the model meets the performance thresholds
        self.assertGreaterEqual(
            accuracy, accuracy_threshold,
            f"Model accuracy {accuracy:.5f} is below the threshold {accuracy_threshold}"
        )
        self.assertGreaterEqual(
            f3_score, f3_threshold,
            f"Model F3 score {f3_score:.5f} is below the threshold {f3_threshold}"
        )


if __name__ == '__main__':
    unittest.main()
        