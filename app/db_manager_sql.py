import csv
import sqlite3
from datetime import datetime


class DatabaseManagerSQL:
    """ Database Design:
    - Patient : 
        - mrn: INTEGER, PRIMARY KEY,
        - birthday: DATETIME, DEFAULT NULL, 
        - sex: INTEGER, CHECK(sex IN (0, 1)) DEFAULT NULL
    - Testing :
        - id: INTEGER, PRIMARY KEY AUTOINCREMENT,
        - mrn: INTEGER, FOREIGN KEY (mrn) REFERENCES patient (mrn)
        - time: DATETIME, 
        - result: FLOAT
    """

    def __init__(self, db_path: str):
        sqlite3.register_adapter(datetime, lambda dt: dt.strftime("%Y-%m-%d %H:%M:%S"))
        sqlite3.register_converter("DATETIME", lambda s: datetime.strptime(s.decode("utf-8"), "%Y-%m-%d %H:%M:%S"))

        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.c = self.conn.cursor()
        self.create_tables()


    def close(self):
        self.conn.close()


    def create_tables(self):
        with self.conn:
            self.c.execute("""
                CREATE TABLE IF NOT EXISTS patient (
                    mrn INTEGER PRIMARY KEY,
                    birthday DATETIME DEFAULT NULL,
                    sex INTEGER CHECK(sex IN (0, 1)) DEFAULT NULL
                )
            """)
            self.c.execute("""
                CREATE TABLE IF NOT EXISTS testing (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mrn INTEGER,
                    time DATETIME,
                    result FLOAT,
                    FOREIGN KEY (mrn) REFERENCES patient (mrn)
                )
            """)


    def _batch_insert(self, patient_data, testing_data):
        with self.conn:
            if patient_data:
                self.c.executemany("INSERT INTO patient (mrn) VALUES (?)", patient_data)
            if testing_data:
                self.c.executemany("INSERT INTO testing (mrn, time, result) VALUES (?, ?, ?)", testing_data)


    def load_from_csv(self, csv_path: str, batch_size=1500):
        file = open(csv_path, 'r')
        csv_file = csv.reader(file)
        header = next(csv_file)

        patient_data = []
        testing_data = []

        for cnt, raw_data in enumerate(csv_file, start=1):
            mrn = int(raw_data[0])
            patient_data.append((mrn,))
            raw_data.pop(0)

            for i in range(0, len(raw_data), 2):
                try:
                    ts = datetime.strptime(raw_data[i], '%Y-%m-%d %H:%M:%S')
                    val = float(raw_data[i+1])
                    testing_data.append((mrn, ts, val))
                except ValueError:
                    continue

            if cnt % batch_size == 0:  
                self._batch_insert(patient_data, testing_data)
                patient_data.clear()
                testing_data.clear()

        if patient_data or testing_data:
            self._batch_insert(patient_data, testing_data)
        file.close()


    def insert_patient(self, mrn: int, birthday=None, sex=None):
        with self.conn:
            self.c.execute("""
                INSERT INTO patient (mrn, birthday, sex) VALUES (?, ?, ?)
                ON CONFLICT(mrn) DO UPDATE SET
                    birthday = COALESCE(patient.birthday, excluded.birthday),
                    sex = COALESCE(patient.sex, excluded.sex);
                """,
                (mrn, birthday, sex)
            )


    def insert_test_result(self, mrn: int, time: datetime, result: float):
        with self.conn:
            self.c.execute(
                "INSERT INTO testing (mrn, time, result) VALUES (?, ?, ?)",
                (mrn, time, result)
            )


    def get_patient_data(self, mrn: int):
        with self.conn:
            patient = self.c.execute(
                "SELECT birthday, sex FROM patient WHERE mrn = ?",
                (mrn,)
            ).fetchone()

            if not patient:
                return {
                    "mrn": mrn,
                    "birthday": None,
                    "sex": None,
                    "tests": [],
                }

            tests = self.c.execute(
                "SELECT time, result FROM testing WHERE mrn = ? ORDER BY time",
                (mrn,)
            ).fetchall()

        return {
            "mrn": mrn,
            "birthday": patient[0],
            "sex": patient[1],
            "tests": [{"time": row[0], "result": row[1]} for row in tests]
        }  


if __name__ == "__main__":
    import os
    
    history = "./data/history.csv"
    database = "./data/database.db"

    if os.path.exists(database):
        db = DatabaseManagerSQL(database)
        print(f'-INIT: Database exists at {database}.')
    elif os.path.exists(history):
        print(f'-INIT: Creating SQLite database using history file at {history}.', end='', flush=True)
        db = DatabaseManagerSQL(database)
        db.load_from_csv(history)
        print(f'-INIT: SQLite database Created using history file at {history}.')
    else:
        raise ValueError(f'-ERROR: Neither history file nor database file exist.')
    
    # search for patient's data
    patient_data = db.get_patient_data(160064)
    print(patient_data)

    db.close()
