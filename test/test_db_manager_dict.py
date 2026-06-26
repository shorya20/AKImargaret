import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import time
import unittest
from datetime import datetime
from app.db_manager_dict import DatabaseManagerDict


class TestDatabaseManagerDict(unittest.TestCase):

    def setUp(self):
        """Initialize a new instance of the DatabaseManagerDict for each test."""
        self.db = DatabaseManagerDict()

    def tearDown(self):
        """Clear the database after each test."""
        self.db.close()

    def test_insert_patient(self):
        """Test inserting a patient and retrieving their data."""
        self.db.insert_patient(12345, datetime(1990, 1, 1), 1)
        patient_data = self.db.get_patient_data(12345)

        self.assertIsNotNone(patient_data)
        self.assertEqual(patient_data["birthday"], datetime(1990, 1, 1))
        self.assertEqual(patient_data["sex"], 1)
        self.assertEqual(patient_data["tests"], [])

    def test_insert_test_result(self):
        """Test inserting test results and retrieving them."""
        test_time = datetime(2024, 1, 1, 12, 0, 0)
        self.db.insert_patient(12345, datetime(1990, 1, 1), 1)
        self.db.insert_test_result(12345, test_time, 4.5)

        patient_data = self.db.get_patient_data(12345)
        self.assertEqual(len(patient_data["tests"]), 1)
        self.assertEqual(patient_data["tests"][0], (test_time, 4.5))

    def test_get_nonexistent_patient(self):
        """Test retrieving a patient that does not exist."""
        patient_data = self.db.get_patient_data(99999)
        self.assertIsNone(patient_data)

    def test_insert_test_result_for_new_patient(self):
        """Test inserting test results for a patient not previously added."""
        test_time = datetime(2024, 1, 1, 12, 0, 0)
        self.db.insert_test_result(67890, test_time, 3.2)

        patient_data = self.db.get_patient_data(67890)
        self.assertIsNotNone(patient_data)
        self.assertIsNone(patient_data["birthday"])
        self.assertIsNone(patient_data["sex"])
        self.assertEqual(len(patient_data["tests"]), 1)
        self.assertEqual(patient_data["tests"][0], (test_time, 3.2))

    def test_load_from_csv(self):
        """Test loading patient data from a CSV file."""
        sample_csv = "test_data.csv"

        # Create a test CSV file
        with open(sample_csv, "w") as f:
            f.write("mrn,time,result\n")
            f.write("1001,2024-01-01 12:00:00,5.5\n")
            f.write("1002,2024-01-02 14:30:00,6.8\n")

        self.db.load_from_csv(sample_csv)

        # Check if data is loaded correctly
        patient_1001 = self.db.get_patient_data(1001)
        self.assertIsNotNone(patient_1001)
        self.assertEqual(len(patient_1001["tests"]), 1)

        patient_1002 = self.db.get_patient_data(1002)
        self.assertIsNotNone(patient_1002)
        self.assertEqual(len(patient_1002["tests"]), 1)

    def test_performance_10000_writes(self):
        """Test writing 10,000 patient records within 1 minute."""
        start_time = time.time()

        for i in range(10000):
            self.db.insert_patient(i, datetime(1980, 1, 1), i % 2)
            self.db.insert_test_result(i, datetime(2024, 1, 1, 12, 0, 0), 5.0)

        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"\nTime taken for 10,000 writes: {elapsed_time:.2f} seconds")
        self.assertTrue(elapsed_time < 60, "Write operations took too long!")

    def test_performance_10000_reads(self):
        """Test reading 10,000 patient records within 1 minute."""
        # Pre-fill the database with 10,000 patients
        for i in range(10000):
            self.db.insert_patient(i, datetime(1980, 1, 1), i % 2)

        start_time = time.time()

        for i in range(10000):
            _ = self.db.get_patient_data(i)

        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"\nTime taken for 10,000 reads: {elapsed_time:.2f} seconds")
        self.assertTrue(elapsed_time < 60, "Read operations took too long!")


if __name__ == "__main__":
    unittest.main()
