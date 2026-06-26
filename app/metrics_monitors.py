from prometheus_client import Counter, Gauge, Histogram

# Prometheus Monitors ---------------------------------------------------------------------------
msg_recived_total = Counter("msg_recived_total", "Total number of messages received")
msg_replied_total = Counter("msg_replied_total", "Total number of messages replied")
lims_before_pas = Counter("lims_before_pas", "Number of times for getting LIMS messages before any PAS messages of a patient")

test_received_total = Counter("test_received_total", "Total number of blood test results received")
aki_positive_total = Counter("aki_positive_total", "Total number of positive prediction of the AKI model")
test_result_distribution = Histogram(
    "test_result_distribution", "Distribution of blood test result values",
    buckets=[20, 50, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 250, 300, 400, 500, 1000, 5000, 10000]
)
aki_positive_distribution = Histogram(
    "aki_positive_distribution", "Distribution of positive prediction probabilities of the AKI model",
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 1.0]
)

pager_request_failed_total = Counter("pager_request_failed_total", "Number of pager request failures (non-200 responses)")
mllp_reconnections_total = Counter("mllp_reconnections_total", "Number of times the MLLP socket reconnected")
parser_error_total = Counter("parser_error_total", "Total number of parser errors (indicating bad data)")
unknown_error_total = Counter("unknown_error_total", "Total number of unknown errors")

inference_time = Gauge("inference_time", "The latest inference time")
inference_time_distribution = Histogram(
    "inference_time_distribution", "Distribution of the inference times",
    buckets=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.1, 0.5, 1, 3, 10, 30, 60]
)
# END of Prometheus Monitors ---------------------------------------------------------------------