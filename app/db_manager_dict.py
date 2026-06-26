import csv
from datetime import datetime


class DatabaseManagerDict:
    """ Database Design:
    - key:
        mrn : integer, unique key
    - value: { # A dictionary with the following structure
        "birthday"  : datatime,     # or None
        "sex"       : integer,      # 0 or 1 or None
        "tests"     : list of tuple # [(datetime, float), ..., (datetime, float)]
        }
    """

    def __init__(self):
        self.dict = {}


    def close(self):
        self.dict.clear()


    def insert_patient(self, mrn: int, birthday=None, sex=None):
        if mrn in self.dict:
            self.dict[mrn]['birthday'] = birthday
            self.dict[mrn]['sex'] = sex
        else:
            self.dict[mrn] = {
                "birthday": birthday,
                "sex": sex,
                "tests": []
            }


    def insert_test_result(self, mrn: int, time: datetime, result: float):
        if mrn in self.dict:
            self.dict[mrn]["tests"].append((time, result))
        else:
            self.dict[mrn] = {
                "birthday": None,
                "sex": None,
                "tests": [(time, result)]
            }


    def get_patient_data(self, mrn: int):
        if mrn in self.dict:
            return self.dict[mrn]
        else:
            return {
                "birthday": None,
                "sex": None,
                "tests": []
            }


    def load_from_csv(self, csv_path: str):
        file = open(csv_path, 'r')
        csv_file = csv.reader(file)
        header = next(csv_file)

        cnt = 0
        for raw_data in csv_file:
            cnt += 1
            mrn = int(raw_data[0])
            self.dict[mrn] = {
                "birthday": None,
                "sex": None,
                "tests": []
            }

            raw_data.pop(0)
            for i in range(0, len(raw_data), 2):
                try:
                    ts = datetime.strptime(raw_data[i], '%Y-%m-%d %H:%M:%S')
                    val = float(raw_data[i+1])
                    self.dict[mrn]["tests"].append((ts, val))
                except ValueError:
                    continue
        print(f"-NOTICE: Loading process finished, Loaded {cnt} data.")
        file.close()


if __name__ == "__main__":
    import os
    
    history = "./data/history.csv"

    if os.path.exists(history):
        print(f'-INIT: Creating database using history file at {history}.')
        db = DatabaseManagerDict()
        db.load_from_csv(history)
        print(f'-INIT: Database Created using history file at {history}.')
    else:
        raise ValueError(f'-ERROR: Neither history file nor database file exist.')
    
    # search for patient's data
    patient_data = db.get_patient_data(160064)
    print(patient_data)

    db.close()
