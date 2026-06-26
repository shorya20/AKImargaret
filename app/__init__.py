import io
import os
import time
import socket
import signal
import requests
import argparse
import threading
from datetime import datetime
from typing import Optional, TextIO

from app.xgb_model import XgbModel
from app.hl7_parser import hl7_parser
from app.data_processor import DataProcessor
from app.db_manager_sql import DatabaseManagerSQL
from app.db_manager_dict import DatabaseManagerDict
from app.metrics_monitors import *


class APP:

    def __init__(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--mode", default="local", help="local - local testing; online - online testing.")
        parser.add_argument("--model", default="./model/xgb.json", help="A pre-trained XGBoost model.")
        parser.add_argument("--history", default="./data/history.csv", help="A csv file to create database.")
        parser.add_argument("--database", default="./data/database.db", help="A SQLite database with patients' data.")
        parser.add_argument("--db_type", default="sqlite", help="sqlite - using sqlite database; dict - using a memory dictionary.")
        flags = parser.parse_args()

        # Monitoring the SIGTERM and SIGINT signal, for gracefully shutdown
        signal.signal(signal.SIGINT, self.handle_sigint)
        signal.signal(signal.SIGTERM, self.handle_sigterm)
        self.shutdown_flag = False

        # Assign host and port and based on running mode
        if flags.mode == 'local':
            mllp_host, mllp_port = self.split_host_port("127.0.0.1:8440")
            pager_host, pager_port = self.split_host_port("127.0.0.1:8441")
        else:
            mllp_host, mllp_port = self.split_host_port(os.environ['MLLP_ADDRESS'])
            pager_host, pager_port = self.split_host_port(os.environ['PAGER_ADDRESS'])
        self.MLLP = (mllp_host, mllp_port)
        self.PAGER = (pager_host, pager_port)
        print(f'-INIT: MLLP {mllp_host}:{mllp_port}, PAGER {pager_host}:{pager_port}.')

        # Load pre-trained model for AKI prediction
        self.model = XgbModel(flags.model)
        print(f'-INIT: Model loaded from {flags.model}.')

        # Create data preprocessor
        self.dp = DataProcessor()
        print('-INIT: Data processor created.')

        # Load database for history management
        self.init_database(flags.db_type, flags.history, flags.database)


    def init_database(self, db_type, history, database):
        start_time = time.time()
        self.db_type = db_type

        if db_type == "sqlite":
            if os.path.exists(database):
                print(f'-INIT DATABASE: Database exists at {database}.')
                self.db = DatabaseManagerSQL(database)
            elif os.path.exists(history):
                print(f'-INIT DATABASE: Creating SQLite database {database} using history file at {history}.')
                self.db = DatabaseManagerSQL(database)
                self.db.load_from_csv(history)
            else:
                raise ValueError(f'-ERROR: Neither history file nor database file exist.')
        
        else:
            if db_type != "dict":
                print(f"-WARNING: Database type {db_type} does not exist. Use dict in default.")
            
            if os.path.exists(history):
                print(f'-INIT DATABASE: Creating database using history file at {history}.')
                self.db = DatabaseManagerDict()
                self.db.load_from_csv(history)
            else:
                raise ValueError(f'-ERROR: History file does not exist.')
        
        print(f'-INIT DATABASE: Database {db_type} loaded in {(time.time()-start_time):.6f}s.')

    
    def handle_sigint(self, signum, frame):
        self.shutdown_flag = True
        self.shutdown_type = "SIGINT"
        self.shutdown_stime = time.time()
        self.shutdown_ltime = time.localtime()


    def handle_sigterm(self, signum, frame):
        self.shutdown_flag = True
        self.shutdown_type = "SIGTERM"
        self.shutdown_stime = time.time()
        self.shutdown_ltime = time.localtime()

    
    def handle_zerodata(self):
        self.shutdown_flag = True
        self.shutdown_type = "ZERO DATA"
        self.shutdown_stime = time.time()
        self.shutdown_ltime = time.localtime()


    def shutdown(self):
        self.db.close()
        print(f"-EXIT: Database closed successfully.")
        print(f"-EXIT: Received {self.shutdown_type} at {time.strftime('%Y-%m-%d %H:%M:%S', self.shutdown_ltime)}.")
        print(f"-EXIT: System shut down gracefully in {time.time() - self.shutdown_stime}s.")
 

    # [HELPER] Split host and prot from a single string
    def split_host_port(self, address: str):
        if ":" in address:
            host, port = address.rsplit(":", 1)
            try:
                port = int(port)
                return host, port
            except ValueError:
                print(f'-ERROR: {address} is incorrect.')
        return address, None


    # [HELPER] Create message using MLLP
    def create_message(self, msg_type):
        msg = bytes(chr(0x0b), "ascii")
        curr_time = datetime.now().strftime("%Y%m%d%H%M%S")
        msg += bytes("MSH|^~\&|||||" + curr_time + "||ACK|||2.5", "ascii")
        msg += bytes(chr(0x0d), "ascii")
        msg += bytes("MSA|" + msg_type, "ascii")
        msg += bytes(chr(0x1c) + chr(0x0d), "ascii")
        return msg


    # [HELPER] Send pager request to server (with retrying)
    # [But we also have to make sure alerts delivered within 3 seconds of having the data]
    def page_request(self, mrn, max_attempt=5):
        url = f"http://{self.PAGER[0]}:{self.PAGER[1]}/page"

        for i in range(max_attempt):
            try:
                response = requests.post(url, data=mrn, timeout=5)
                if response.status_code == 200:
                    print(f"-PAGER: Alert AKI for patient {mrn} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")
                    return
            except requests.RequestException as e:
                print(f"-PAGER ERROR: Pager request failed ({e}), retrying {i+1}/{max_attempt}...")
                time.sleep(2 ** i)
        pager_request_failed_total.inc()
        print(f"-PAGER ERROR: Pager request failed after {max_attempt} retries. [{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}]")


    # [LOGGER] Print system status for every given minute(s)
    def log_timestamp(self, time_gap=60*5):
        while True:
            time.sleep(int(time_gap))
            print(f"-TIMESTAMP: System is still running at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")


    def run(self, y_pred_file: Optional[TextIO]=None):
        """ Runs the main control loop to process incoming messages.

        @Parameters:
         - y_pred_file (Optional[io.TextIOWrapper]): A writable file object (opened with 'w' mode)
            or None. If provided, code will write in model predictions for each LIMS messages, so
            it must be a writable file.
        """
        if y_pred_file is not None:
            if not isinstance(y_pred_file, io.TextIOWrapper) or not y_pred_file.writable():
                raise ValueError("-ERROR: y_pred_file must be None or a writable file object")
            y_pred_file.write(f"mrn,date,result,y_pred,aki\n")

        self.time_logger = threading.Thread(target=self.log_timestamp, args=(60*5,), daemon=True)
        self.time_logger.start()

        while not self.shutdown_flag:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    print(f"-MLLP CONNECT: Attempting to connect to MLLP server at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")
                    mllp_reconnections_total.inc()
                    s.settimeout(20)   # For connecting
                    s.connect((self.MLLP[0], self.MLLP[1]))
                    s.settimeout(5)    # For recieving
                    print(f"-MLLP CONNECT: Successed in connecting to MLLP server at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")

                    while not self.shutdown_flag:
                        try:
                            # The programs after will be blocked and forced to wait until some data is received.
                            data = s.recv(1024)

                            if len(data) == 0:
                                print("-NOTICE: Connection closed by server.")
                                if y_pred_file is not None:
                                    y_pred_file.close()
                                    # We only want to shutdown app when we are doing testing locally,
                                    # When deployed, there'll be no io file, thus app won't be shutdown 
                                    self.handle_zerodata()
                                raise socket.error
                            msg_recived_total.inc()
                            start_time = time.time()

                            try:
                                parsed_dict = hl7_parser(data)
                            except Exception as e:
                                print(f"-PARSER ERROR: Possible bad data. Error message {e}.")
                                parsed_dict = {
                                    "type": "BAD",
                                    "mrn": None,
                                }

                            if parsed_dict["type"] == 'PAS':
                                print(f"-MSG INCOMING: PAS message for {parsed_dict['mrn']} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")
                                # Save information to database
                                self.db.insert_patient(parsed_dict["mrn"], parsed_dict["birthday"], parsed_dict["sex"])
                            
                            elif parsed_dict["type"] == 'LIMS':
                                print(f"-MSG INCOMING: LIMS message for {parsed_dict['mrn']} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}.")
                                test_received_total.inc()
                                test_result_distribution.observe(parsed_dict['result'])
                                dict_data = self.db.get_patient_data(parsed_dict["mrn"])
                                if dict_data['sex'] == None:
                                    lims_before_pas.inc()

                                if self.db_type == 'sqlite':
                                    latest_data = {"time": parsed_dict['time'].strftime("%Y-%m-%d %H:%M:%S"), "result": parsed_dict['result']}
                                    x_features = self.dp.generate_feature_from_sql(dict_data, latest_data)
                                else:
                                    latest_data = (parsed_dict['time'],parsed_dict['result'])
                                    x_features = self.dp.generate_feature_from_dict(dict_data, latest_data)
                                y_pred_prob = self.model.predict(x_features)
                                
                                if y_pred_prob[0] > 0.5:
                                    # Send page request if inferred AKI
                                    print(f"-MODEL: AKI detected for {parsed_dict['mrn']} with a probability of {y_pred_prob[0]:.6f}")
                                    aki_positive_total.inc()
                                    aki_positive_distribution.observe(y_pred_prob[0])
                                    self.page_request((bytes(str(parsed_dict["mrn"]), "ascii")))
                                
                                if y_pred_file is not None:
                                    y_pred_file.write(f"{parsed_dict['mrn']},{parsed_dict['time']},{parsed_dict['result']},{y_pred_prob[0]:.6f},{y_pred_prob[0]>0.5}\n")

                                # Update test result to database
                                self.db.insert_test_result(parsed_dict["mrn"], parsed_dict["time"], parsed_dict["result"])

                            elif parsed_dict["type"] == 'BAD':
                                parser_error_total.inc()

                            # Send message acknowledgement to server
                            msg = self.create_message("AA")
                            s.sendall(msg)
                            msg_replied_total.inc()
                            end_time = time.time()-start_time
                            print(f"-MSG ACKNOWLEDAING: Acknowledged message for {parsed_dict['mrn']} in {end_time:.6f}s.")

                            inference_time.set(end_time)
                            inference_time_distribution.observe(end_time)

                        # Recieve time out [s.recv()]
                        except socket.timeout as e:
                            continue
                        # Fail to recieve [s.recv()]
                        except socket.error as e:
                            print(f"-MLLP ERROR: Socket error {e}, reconnecting...")
                            break
                        except Exception as e:
                            print(f"!UNKNOW ERROR: Unexpected error {e}, reconnecting...")
                            unknown_error_total.inc()
                            try:
                                s.close()
                            except:
                                raise socket.error
                            raise socket.error

            # Fail to connect [s.connect()]
            except socket.error:
                print(f"-MLLP ERROR: Connection failed at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}, retrying in 10s...")
                time.sleep(10)

        # Graceful Shutdown
        self.shutdown()
