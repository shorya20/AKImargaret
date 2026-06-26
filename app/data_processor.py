import os
import csv
import numpy as np
from datetime import datetime


class DataProcessor():
    """
    A class to preprocess raw data for use in machine learning models. 
    Includes functionality for feature generation and data preparation
    from CSV files, SQLite database or a dictionary database.
    """

    def __init__(self):
        """ Initialize the DataProcessor with predefined parameters for 
        feature scaling and thresholds.
        """
        # Maximum possible age for normalization
        self.max_age = 90
        # Threshold for detecting significant changes in the recent interval
        self.thershold_recent_change = 26
        # 7 days in seconds, used for filtering recent data
        self.recent_time_interval = 60*60*24*7


    def get_time_value_pairs(self, raw_data):
        """ Convert raw time-value string data into structured time-value pairs.
        
        @Parameters:
        - raw_data (list): A list of strings where even indices are timestamps 
            and odd indices are corresponding values.

        @Returns:
        - list: A list of tuples containing time differences (in seconds) 
            relative to the latest timestamp and their associated values.
        """
        # Filter out empty strings from the input list
        filtered_list = [item for item in raw_data if item != ""]

        pairs = []  # List to store timestamp-value pairs
        for i in range(0, len(filtered_list), 2):
            try:
                ts = datetime.fromisoformat(filtered_list[i])
                val = float(filtered_list[i + 1])
                pairs.append((ts, val))
            except:
                # Handle malformed data
                print(f"!WARNING: The data contains missing values.")

        # Sort the pairs by timestamp
        pairs.sort(key=lambda x:x[0])

        # Calculate time differences relative to the most recent timestamp
        base_time = pairs[-1][0]
        result = [(int((base_time-ts).total_seconds()), val) for ts, val in pairs]

        return result
    

    def feature_stitching(self, age, sex, ts_val_pairs):
        """ Extract features from time & value pairs.

        @Parameters:
        - age (int): A person's age.
        - sex (int): A person's sex, 0 for female, 1 for male.
        - ts_val_pairs (list): A sorted list of (time, value).

        @Returns:
        - list: A list of stitched features.
        """
        val_newest = ts_val_pairs[-1][1]    # Get the most recent value
        
        # Initialize lists for value statistics
        vals_all = []               # All the values
        vals_recent = []            # Values of timestamps within the recent interval
        vals_recent_changed = []    # Significant changes in the recent interval

        # Compute features for all values and recent data
        for ts, val in ts_val_pairs:
            vals_all.append(val)

            # Check if the timestamp is within the recent interval
            if ts <= self.recent_time_interval:
                vals_recent.append(val)
                vals_recent_changed.append((val_newest - val > self.recent_time_interval))                          
        
        # Flags for data characteristics
        flag_recent_changed = True if any(vals_recent_changed) else False
        flag_have_recent_data = True if len(vals_recent)>1 else False

        # Generate the feature vector
        features = [age, sex, val_newest, flag_recent_changed, flag_have_recent_data, 
            np.min(vals_all), np.max(vals_all), np.median(vals_all), np.mean(vals_all), np.std(vals_all),
            np.min(vals_recent), np.max(vals_recent), np.median(vals_recent), np.mean(vals_recent), np.std(vals_recent),
        ]

        return features


    def generate_feature_from_strlist(self, raw_data, header):
        """ Generate features from raw data and a header row.

        @Parameters:
        - raw_data (list): Raw data corresponding to the header.
        - header (list): List of column names.

        @Returns:
        - list: A list of features extracted and computed from the input data.
        """
        # Extract age and normalize it
        age_row = header.index('age')
        sex_row = header.index('sex')
        age = int(age_row)/self.max_age

        # Convert sex to binary: male (1) or female (0)
        sex = 1 if sex_row=='m' else 0

        # Remove age and sex from the raw data as they are processed
        del raw_data[sex_row], raw_data[age_row]
        
        # Process time-value pairs
        ts_val_pairs = self.get_time_value_pairs(raw_data)
        if len(ts_val_pairs)==0:    # Ensure at least one valid pair exists
            raise ValueError("!ERROR: Expect at least one pair of data")
        
        return self.feature_stitching(age, sex, ts_val_pairs)
    

    def generate_feature_from_sql(self, dict_data: dict, latest_data=None):
        """ Generate features from sql selected data and the latest result.

        @Parameters:
        - dict_data (dict): Dictionary of data from SQLite.
        - latest_data (dict): Dictionary of the lateset testing result. (optional).

        @Returns:
        - list: A list of features extracted and computed from the input data.
        """

        # If latest data applies, append it to the dict_data to ensure uniformity
        if isinstance(latest_data, dict):
            dict_data['tests'].append(latest_data)
        
        # Ensure at least one valid pair exists
        if len(dict_data['tests'])==0:
            raise ValueError("!ERROR: Expect at least one pair of data")
        
        # Since the time data extracted from the database is string, the pairing needs to be processed here
        pairs = []
        for test in dict_data['tests']:
            ts = datetime.fromisoformat(test['time'])
            val = float(test['result'])
            pairs.append((ts, val))
        pairs.sort(key=lambda x:x[0])

        # Calculate time differences relative to the most recent timestamp
        base_time = pairs[-1][0]
        ts_val_pairs = [(int((base_time-ts).total_seconds()), val) for ts, val in pairs]
                
        # [Feature AGE] Extract age and normalize it
        if dict_data.get('birthday'):
            birthday = datetime.strptime(dict_data['birthday'], "%Y-%m-%d %H:%M:%S")
            age = int(base_time.year - birthday.year)/self.max_age
        else:
            age = 40/self.max_age
            print(f"-WARNING: Age not exist, set to {age*self.max_age} as default.")
        
        # [Feature SEX]
        sex = dict_data['sex'] if dict_data.get('sex') else 0

        features = self.feature_stitching(age, sex, ts_val_pairs)
        return np.array(features).reshape((1,-1))
    
      
    def generate_feature_from_dict(self, dict_data: dict, latest_data=None):
        """ Generate features from dictionary data and the latest result.

        @Parameters:
        - dict_data (dict): Dictionary of data from a dictionary database.
        - latest_data (tuple): Tuple of the lateset testing result. (optional).

        @Returns:
        - list: A list of features extracted and computed from the input data.
        """

        # If latest data applies, append it to the dict_data to ensure uniformity
        if isinstance(latest_data, tuple):
            dict_data['tests'].append(latest_data)
        
        # Ensure at least one valid pair exists
        if len(dict_data['tests'])==0:
            raise ValueError("!ERROR: Expect at least one pair of data")
        
        pairs = dict_data['tests']
        pairs.sort(key=lambda x:x[0])
        base_time = pairs[-1][0]
        ts_val_pairs = [(int((base_time-ts).total_seconds()), val) for ts, val in pairs]
                
        # [Feature AGE] Extract age and normalize it
        if dict_data.get('birthday'):
            birthday = dict_data['birthday']
            age = int(base_time.year - birthday.year)/self.max_age
        else:
            age = 40/self.max_age
            print(f"-WARNING: Age not exist, set to {age*self.max_age} as default.")

        # [Feature SEX]
        sex = dict_data['sex'] if dict_data.get('sex') else 0

        features = self.feature_stitching(age, sex, ts_val_pairs)
        return np.array(features).reshape((1,-1))
    
    
    def pipeline_from_csv(self, csv_path):
        """ Load data from a CSV file and process it into feature-label pairs.

        @Parameters:
        - csv_path (str): Path to the CSV file.

        @Returns:
        - tuple: Two numpy arrays, one for features and one for labels (if available).
        """
        if not os.path.exists(csv_path):
            raise ValueError(f"!ERROR: {csv_path} does not exist.")

        csv_file = csv.reader(open(csv_path))
        header = next(csv_file) # Read the header row

        # Check if the target column 'aki' is included
        aki_included = True if "aki" in header else False
        aki_col = header.index('aki') if aki_included else -1

        labels = []
        features = []

        # Process each row in the CSV file
        for raw_data in csv_file:
            if aki_included:
                # Extract and remove the label column if present
                labels.append(True if raw_data[aki_col]=='y' else False)
                del raw_data[aki_col]
            
            # Generate features for the current row
            features.append(self.generate_feature_from_strlist(raw_data, header))

        return np.array(features), np.array(labels)
    