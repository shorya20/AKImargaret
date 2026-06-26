import os
import logging
import requests
import argparse
from datetime import datetime

from app.xgb_model import XgbModel
from app.data_processor import DataProcessor
from app.db_manager_sql import DatabaseManagerSQL
from app.db_manager_dict import DatabaseManagerDict

from app_dev.client import MLLPClient
from app_dev.hl7parser import HL7Parser, ADTMessageParser, ORUMessageParser


class MessageHandler:
    
    def __init__(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        parser = argparse.ArgumentParser()
        parser.add_argument("--mode", default="local", help="local - local testing; online - online testing.")
        parser.add_argument("--model", default="./model/xgb.json", help="A pre-trained XGBoost model.")
        parser.add_argument("--history", default="./data/history.csv", help="A csv file to create SQLite database.")
        parser.add_argument("--database", default="./data/database.db", help="A SQLite database with patients' data.")
        parser.add_argument("--db_type", default="dict", help="sqlite - using sqlite datebase; dict - using a in memory dictionary.")
        flags = parser.parse_args()

        # Assign host and port and based on running mode
        if flags.mode == 'local':
            mllp_host, mllp_port = self.split_host_port("127.0.0.1:8440")
            pager_host, pager_port = self.split_host_port("127.0.0.1:8441")
        else: 
            mllp_host, mllp_port = self.split_host_port(os.environ['MLLP_ADDRESS'])
            pager_host, pager_port = self.split_host_port(os.environ['PAGER_ADDRESS'])
        
        try:
            self.admitted_patients = set()

            # Load pre-trained model for AKI prediction
            self.model = XgbModel(flags.model)
            self.logger.info(f'Model loaded from {flags.model}.')

            # Create data preprocessor
            self.dp = DataProcessor()
            self.logger.info(f'DataProcessor created.')

            # Load database for history management
            self.init_database(flags.db_type, flags.history, flags.database)
            
            # Create parser, client and pager
            self.parser = HL7Parser()
            self.client = MLLPClient(mllp_host, mllp_port)
            self.pager_url = f"http://{pager_host}:{pager_port}/page"
            self.logger.info(f'MLLP {mllp_host}:{mllp_port}, PAGER {pager_host}:{pager_port}')

        except Exception as e:
            self.logger.error(f"Initialization error: {e}")
            raise

    def init_database(self, db_type, history, database):
        self.db_type = db_type

        if db_type == "sqlite":
            if os.path.exists(database):
                self.db = DatabaseManagerSQL(database)
                self.logger.info(f'-INIT: Database exists at {database}.')
            elif os.path.exists(history):
                self.logger.info(f'-INIT: Creating SQLite database using history file at {history}.')
                self.db = DatabaseManagerSQL(database)
                self.logger.info(f'-INIT: Loading data from history file at {history}.')
                self.db.load_from_csv(history)
                self.logger.info(f'-INIT: SQLite database Created using history file at {history}.')
            else:
                raise ValueError(f'-ERROR: Neither history file nor database file exist.')
        
        elif db_type == "dict":
            if os.path.exists(history):
                self.logger.info(f'-INIT: Creating database using history file at {history}.')
                self.db = DatabaseManagerDict()
                self.db.load_from_csv(history)
                self.logger.info(f'-INIT: Database Created using history file at {history}.')
            else:
                raise ValueError(f'-ERROR: History file does not exist.')
        
        else:
            raise ValueError(f'-ERROR: Database type {db_type} does not exist.')


    def split_host_port(self, address: str):
        if ":" in address:
            host, port = address.rsplit(":", 1)
            try:
                port = int(port)
                return host, port
            except ValueError:
                print(f'-ERROR: {address} is incorrect.')
        return address, None
    

    def close(self):
        """Close database connection."""
        if hasattr(self, 'db'):
            self.db.close()
            self.logger.info('Database connection closed.')


    def handle_message(self, message: bytes) -> bool:
        try:
            logging.debug(f"Received raw message: {message}")
            parsed = self.parser.parse(message)
            if not parsed:
                logging.warning("Failed to parse message")
                return False
            
            if isinstance(parsed, ADTMessageParser):
                logging.info(f"Processing ADT message for MRN: {parsed.mrn}")
                result = self._handle_adt(parsed)
                logging.debug(f"ADT handling result: {result}")
                return result
            elif isinstance(parsed, ORUMessageParser):
                if parsed.test_type == "CREATININE":
                    logging.info(f"Processing Creatinine result for MRN: {parsed.mrn}")
                    result = self._handle_oru(parsed)
                    logging.debug(f"ORU handling result: {result}")
                    return result
                else:
                    logging.debug(f"Ignoring non-Creatinine ORU message: {parsed.test_type}")
            return True
                
        except Exception as e:
            logging.error(f"Message handling error: {str(e)}", exc_info=True)
            return False


    def _handle_adt(self, message: ADTMessageParser) -> bool:
        if message.is_admission:
            self.admitted_patients.add(message.mrn)
        else:
            self.admitted_patients.discard(message.mrn)
        return True


    def _handle_oru(self, message: ORUMessageParser) -> bool:

        try:
            if message.mrn not in self.admitted_patients:
                return True  # Ignore results for non-admitted patients
            
            self.db.insert_test_result(message.mrn, message.observation_date, message.test_value)
            patient_data = self.db.get_patient_data(message.mrn)

            if not patient_data:
                logging.warning(f"No patient data found for MRN: {message.mrn}")
                return True  # Acknowledge the message even if patient not found
            
            if self.db_type == 'sqlite':
                latest_data = {"time": message.observation_date.strftime("%Y-%m-%d %H:%M:%S"), "result": message.test_value}
                X_test = self.dp.generate_feature_from_sql(patient_data, latest_data)
            else:
                latest_data = (message.observation_date, message.test_value)
                X_test = self.dp.generate_feature_from_dict(patient_data, latest_data)
            predictions = self.model.predict(X_test)
            
            if predictions[0] > 0.5:
                self._send_alert(message.mrn, message.observation_date)
                
            return True # Acknowledge all messages
        
        except Exception as e:
            logging.error(f"Error processing ORU message: {str(e)}", exc_info=True)
            return False


    def _send_alert(self, mrn: str, timestamp: datetime) -> bool:
        try:
            data = f"{mrn},{timestamp.strftime('%Y%m%d%H%M%S')}"
            response = requests.post(self.pager_url, data=data.encode('ascii'))
            response.raise_for_status()
            return True
        except Exception as e:
            logging.error(f"Alert sending error: {str(e)}")
            return False
    
    
    def run(self):
        try:
            with self.client:
                logging.info("Connected to MLLP server")
                while True:
                    try:
                        logging.info("Waiting for message...")
                        message = self.client.receive_message()
                        logging.info("Received message, processing...")
                        success = self.handle_message(message)
                        self.client.send_acknowledgment(success)
                        logging.info("Message processed and acknowledged")
                    except Exception as e:
                        logging.error(f"Processing error: {str(e)}")
                        break
        except Exception as e:
            logging.error(f"Connection error: {str(e)}")
            raise

        finally:
            self.close()
