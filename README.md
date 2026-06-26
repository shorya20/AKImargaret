# SWEMLS_Team_Name: margaret

> Group project for SWE for Machine Learning Systems

</br>

## Overview

A system for detecting Acute Kidney Injury (AKI) from HL7 messages, deployed with reliability monitoring. Deployed with real time detection with cloud deployement on Kubernetes Service developed with monitoring system developed using Prometheus. 

## How to Use

1. **Install Dependencies**

   Ensure Python 3.12+ is installed. Create and activate virtual environment using:

   ```bash
   pip -m venv ./venv
   source ./venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run Inference System** 

   Run the `main.py` or `main-dev.py`script. Both scripts accept the following command-line arguments:

   - `--mode`: [`local` or `online`] If it runs in local mode, using `127.0.0.1:8440` for the MLLP server and `127.0.0.1:8441` for the Pager server. (Default `local`)
   - `--model`: [`./model/xgb.json`] Path to the pre-trained XGBoost prediction model.
   - `--history`: [`./data/history.csv`] CSV file for initializing the database with historical patient data.
   - `--database`: [`./data/database.db`] SQLite database file (used if `--db_type sqlite` is selected).
   - `--db_type`: [`dict` or `sqlite`] Database type (`dict` for in-memory storage, `sqlite` for persistent storage). (Default `dict`)

   **Example:**

   ```bash
   python main-dev.py --mode local --db_type dict
   ```

   **Note:** When running in `online` mode, you can use the following comments to set the following environment variables: 

   ```bash
   export MLLP_ADDRESS="server_ip:port"
   export PAGER_ADDRESS="server_ip:port"
   ```

3. **Docker Setup (Optional)** Build and run the project in a Docker container:

   ```bash
   docker build -t cw .
   docker run cw
   ```

## Monitoring Metrics

The system exports the following metrics using Prometheus for monitoring and alerting. These metrics are defined in `metrics_monitors.py`.

---

### Message Handling Metrics

| **Metric Name**         | **Type**  | **Description**                                                                 |
|-------------------------|-----------|---------------------------------------------------------------------------------|
| `msg_recived_total`      | Counter   | Total number of HL7 messages received                                           |
| `msg_replied_total`      | Counter   | Total number of HL7 messages acknowledged/replied                               |
| `lims_before_pas`        | Counter   | Number of times LIMS messages are received before PAS messages for a patient    |

---

### Blood Test Metrics

| **Metric Name**         | **Type**  | **Description**                                                                 |
|-------------------------|-----------|---------------------------------------------------------------------------------|
| `test_received_total`    | Counter   | Total number of blood test results received                                     |
| `aki_positive_total`     | Counter   | Total number of positive AKI predictions                                       |
| `test_result_distribution` | Histogram | Distribution of blood test result values (buckets: 20, 50, ..., 10000)          |
| `aki_positive_distribution` | Histogram | Distribution of AKI prediction probabilities (buckets: 0.5, 0.6, ..., 1.0)     |

---

### Error Metrics

| **Metric Name**         | **Type**  | **Description**                                                                 |
|-------------------------|-----------|---------------------------------------------------------------------------------|
| `pager_request_failed_total` | Counter | Number of failed pager requests (non-200 HTTP responses)                        |
| `mllp_reconnections_total` | Counter   | Number of MLLP socket reconnections                                             |
| `parser_error_total`    | Counter   | Total number of parser errors (indicating malformed or invalid data)            |
| `unknown_error_total`   | Counter   | Total number of unknown/unhandled errors                                        |

---

### Performance Metrics

| **Metric Name**         | **Type**  | **Description**                                                                 |
|-------------------------|-----------|---------------------------------------------------------------------------------|
| `inference_time`        | Gauge     | Latest inference time (in seconds)                                              |
| `inference_time_distribution` | Histogram | Distribution of inference times (buckets: 0.0005, 0.001, ..., 60)               |

---

### Application Structure
---
This system is structured as follows:

 - `app`: Contains core application logic.
   - `__init__.py`: Manages the main program control and coordinates other modules.
   - `xgb_model.py`: Loads and run pre-trained XGBoost model
   - `hl7_parser.py`: Parses incoming HL7 messages.
   - `data_processor.py`: Processes patient data to allow model inference.
   - `db_manager_sql.py`: Manages the SQLite database
   - `db_manager_dict.py`: Manages in-memory dictionary database operations.
   - `metrics_monitory.py`: Tracks the Prometheus metrics for monitoring system.

 - `model`: Contains the pre-trained model, this would be `xbj.json`.
 - `data`: Contains the historical patient data `history.csv`.
 - `main.py`: Used as entry point to run App.

#### Special thanks to: Alexander and Ray for their work on this project




