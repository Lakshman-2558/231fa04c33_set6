NUMERIC_FEATURES = [
    "connection_duration_sec",
    "bytes_transferred",
    "packet_count",
    "failed_login_attempts",
    "source_reputation_score",
]
CATEGORICAL_FEATURES = ["service_port", "protocol"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "traffic_label"
LABELS = ["normal", "suspicious"]
