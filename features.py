import pandas as pd, numpy as np, json, ipaddress, hashlib
from urllib.parse import urlsplit, parse_qsl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

names = [
    "url_length",
    "host_length",
    "path_length",
    "host_dots",
    "digits",
    "special_chars",
    "ip_host",
    "https",
    "query_count",
    "suspicious_tokens",
    "hyphens",
    "at_sign",
    "percent_sign",
]


def features(u):
    p = urlsplit(u)
    h = p.hostname or ""
    try:
        ipaddress.ip_address(h)
        ip = 1
    except ValueError:
        ip = 0
    return [
        len(u),
        len(h),
        len(p.path),
        h.count("."),
        sum(c.isdigit() for c in u),
        sum(not c.isalnum() for c in u),
        ip,
        int(p.scheme.lower() == "https"),
        len(parse_qsl(p.query, keep_blank_values=True)),
        sum(
            u.lower().count(t)
            for t in ["login", "verify", "account", "secure", "update"]
        ),
        u.count("-"),
        u.count("@"),
        u.count("%"),
    ]
