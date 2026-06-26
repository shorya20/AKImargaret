import os
import numpy as np
import xgboost as xgb
import sklearn.metrics as sk_metrics


class XgbModel():
    """
    A wrapper class for XGBoost models to simplify tasks.
    """

    def __init__(self, model_file=""):
        """ Initialize the XgbModel class.

        @Parameters:
        - model_file (str): Path to an existing model file. If provided,
            the model will be loaded.
        """
        self.model = None
        self.model_file = model_file

        if model_file != "":
            self.load_model(model_file)


    def load_model(self, model_file):
        """ Load a pre-trained XGBoost model from a file.

        @Parameters:
        - model_file (str): Path to the saved model file.
        """
        if os.path.exists(model_file):
            self.model = xgb.Booster(model_file=model_file)
            self.model_file = model_file
        else:
            raise ValueError(f"!ERROR: {model_file} does not exist.")


    def save_model(self, model_file):
        """ Save the trained XGBoost model to a file.

        @Parameters:
        - model_file (str): Desired file name to save the model.
        """
        # Ensure the file has the correct extension
        if model_file.endswith(".json"):
            self.model.save_model(model_file)
        else:   # Add .json extension if missing
            self.model.save_model(f"{model_file}.json")
        

    def train(self, params, X_train, y_train, X_val=None, y_val=None, epoch = 500, early_stopping=20):
        """ Train an XGBoost model using the given parameters and data.

        @Parameters:
        - params (dict): Hyperparameters for XGBoost training.
        - X_train (numpy.ndarray): Training features.
        - y_train (numpy.ndarray): Training labels.
        - X_val (numpy.ndarray): Validation features (optional).
        - y_val (numpy.ndarray): Validation labels (optional).
        - epoch (int): Number of training iterations (default=500).
        - early_stopping (int): Early stopping to prevent overfitting (default=20).

        @Returns:
        - self: Trained XgbModel instance.
        """
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(f"!ERROR: The number of rows in the matrices do not match.")

        # Convert data to DMatrix format for training
        dtrain = xgb.DMatrix(X_train, label=y_train)
        evals = [(dtrain, 'train'),]

        if isinstance(X_val, np.ndarray) and isinstance(y_val, np.ndarray):
            deval = xgb.DMatrix(X_val, label=y_val)
            evals.append((deval, 'eval'))   # Add validation data to evaluation set

        self.model = xgb.train(params, dtrain, epoch, evals, early_stopping_rounds=early_stopping)

        return self


    def predict(self, X_test):
        """ Predict outcomes using the trained model.
    
        @Parameters:
        - X_test (numpy.ndarray): Test features.

        @Returns:
        - numpy.ndarray: Predicted probabilities.
        """
        if (not isinstance(self.model, xgb.Booster)) and (not isinstance(self.model, xgb.sklearn.XGBModel)):
            raise RuntimeError(f"!ERROR: Model is not trained.")
        
        dtest = xgb.DMatrix(X_test)
        return self.model.predict(dtest)


    def evaluate(self, X, y_true, thershold=0.5, verbose=True):
        """ Evaluate the model's performance.

        @Parameters:
        - X (numpy.ndarray): Features for evaluation.
        - y_true (numpy.ndarray): True labels.
        - thershold (float): Threshold for converting probabilities to 
            binary labels (default=0.5).
        - verbose (bool): If True, print evaluation metrics (default=True).

        @Returns:
        - dict: Dictionary containing F3 score, accuracy, AUC, and confusion matrix.
        """
        data = xgb.DMatrix(X, label=y_true)

        # Predict probabilities and convert probabilities to binary labels
        y_pred_prob = self.model.predict(data)
        y_pred = (y_pred_prob > thershold).astype(int)

        # Calculate evaluation metrics
        beta = 3    # Weighting factor for F3 score
        accuracy = sk_metrics.accuracy_score(y_true, y_pred)
        auc = sk_metrics.roc_auc_score(y_true, y_pred_prob)
        conf_matrix = sk_metrics.confusion_matrix(y_true, y_pred)
        precision = sk_metrics.precision_score(y_true, y_pred)
        recall = sk_metrics.recall_score(y_true, y_pred)
        f3_score = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)

        if verbose:
            print(f"F3 Score: {f3_score}")
            print(f"Accuracy: {accuracy}")
            print(f"AUC: {auc}")
            print(f"Confusion Matrix:\n {conf_matrix}")
        
        return {'f3_score': f3_score, 'accuracy':accuracy, 'auc':auc, 'cm': conf_matrix}
        

# Main function to train models
def main():
    from data_processor import DataProcessor

    THRESHOLD_POSITIVE = 0.5
    XGB_PARAMS = {
        'objective': 'binary:logistic', # Binary classification task
        'eval_metric': 'logloss',       # Logarithmic loss evaluation metric
        'eta': 0.05,                    # Learning rate
        'max_depth': 7,                 # Maximum tree depth
        'subsample': 0.8,               # Subsample ratio of the training instances
        'colsample_bytree': 0.8,        # Subsample ratio of features
        'seed': 42
    }

    model = XgbModel()
    data_processor = DataProcessor()

    # Load training and test data
    X_train, y_train = data_processor.pipeline_from_csv('./data/training.csv')
    X_test, y_test = data_processor.pipeline_from_csv('./data/test.csv')

    # Train the model and evaluate its performance
    model.train(XGB_PARAMS, X_train, y_train, X_test, y_test)
    result = model.evaluate(X_test, y_test, thershold=THRESHOLD_POSITIVE)

    # Save the trained model along with its f3 score
    model_file = f"./model/xgb-{result['f3_score']:.5}.json"
    model.save_model(model_file)
    print(f"Model saved to {model_file}, f3_score is {result['f3_score']:.5}")


if __name__ == "__main__":
    main()
