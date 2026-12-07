"""Shared feature extraction and model construction for training and scoring."""

import json
import math
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

NUMERIC = (
    "handshake_ms retry_count sensor_consistency session_duration_s scan_duration_ms "
    "visible_network_count battery_level storage_free_ratio ram_used_ratio process_count "
    "step_ratio hour_of_day noise_a noise_b noise_c"
).split()
CATEGORICAL = ["connection_type", "os_family", "app_build_channel"]
VERSION = re.compile(r"gcapp(?:[\s/\-]+v?)(\d+)\.(\d+)\.(\d+)", re.I)
OS = re.compile(r"\bos_[a-z]+\b", re.I)
CHANNEL = re.compile(r"\b(?:stable|beta|internal)\b", re.I)
MODELS = ("M1", "M2")
DATA_TREATMENTS = ("log", "missing", "spline", "combined")
LOG_COLUMNS = ["handshake_ms", "session_duration_s", "step_ratio"]
SPLINE_COLUMNS = ["handshake_ms", "retry_count", "sensor_consistency"]
MISSING_COLUMNS = ["sensor_consistency", "battery_level"]


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return number if math.isfinite(number) else np.nan


def parse_sensors(value):
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def raw_features(record, timestamp):
    features = {}
    payload = parse_sensors(record["sensor_payload"])
    if payload is not None:
        features["sensor_count"] = len(payload)
        for sensor, stats in payload.items():
            features[f"sensor_present/{sensor}"] = 1
            if isinstance(stats, dict):
                for stat in ("mean", "var", "n"):
                    number = finite_number(stats.get(stat))
                    if math.isfinite(number):
                        features[f"sensor/{sensor}/{stat}"] = number
                        features[f"sensor/{sensor}/{stat}_available"] = 1

    permissions = record["granted_permissions"]
    if isinstance(permissions, str):
        tokens = {token.strip().lower() for token in permissions.split(";") if token.strip()}
        features["permission_count"] = len(tokens)
        features.update({f"permission/{token}": 1 for token in tokens})

    if pd.notna(timestamp):
        angle = math.tau * (timestamp.hour + timestamp.minute / 60) / 24
        features.update(hour_sin=math.sin(angle), hour_cos=math.cos(angle),
                        weekday=str(timestamp.dayofweek))

    client = record["client_ua"]
    if isinstance(client, str):
        version, os, channel = (pattern.search(client) for pattern in (VERSION, OS, CHANNEL))
        if version:
            features["client_major"] = version[1]
            features["client_major_minor"] = f"{version[1]}.{version[2]}"
        if os:
            features["client_os"] = os[0].lower()
        if channel:
            features["client_channel"] = channel[0].lower()
    return features


def structured_features(frame):
    result = frame[NUMERIC + CATEGORICAL].copy()
    result[NUMERIC] = result[NUMERIC].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return result


def engineered_features(frame):
    timestamps = pd.to_datetime(frame["event_ts"], format="ISO8601", utc=True, errors="coerce")
    return [raw_features(record, timestamp) for record, timestamp in
            zip(frame.to_dict("records"), timestamps)]


def log_nonnegative(values):
    return np.log1p(np.where(values >= 0, values, np.nan))


def make_model(name, treatment=None):
    if name not in MODELS or treatment not in (None, *DATA_TREATMENTS):
        raise ValueError(f"Unknown model or treatment: {name}, {treatment}")
    numeric = NUMERIC.copy()
    transformers = [
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="(missing)"),
                                      OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]
    if treatment in ("log", "combined"):
        transformers.append((
            "log_numeric",
            make_pipeline(FunctionTransformer(log_nonnegative), SimpleImputer(strategy="median"),
                          StandardScaler()),
            LOG_COLUMNS,
        ))
        numeric = [column for column in numeric if column not in LOG_COLUMNS]
    if treatment in ("missing", "combined"):
        transformers.append(("missing", MissingIndicator(features="all"), MISSING_COLUMNS))
    if treatment in ("spline", "combined"):
        transformers.append((
            "spline",
            make_pipeline(SimpleImputer(strategy="median"),
                          SplineTransformer(n_knots=4, degree=2, knots="quantile",
                                            extrapolation="constant", include_bias=False),
                          StandardScaler()),
            SPLINE_COLUMNS,
        ))
    transformers.append(("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                                  StandardScaler()), numeric))
    # Retain the original transformer order for the M1/M2 controls.
    if treatment is None:
        transformers.reverse()
    structured = make_pipeline(FunctionTransformer(structured_features), ColumnTransformer(transformers))
    features = [("structured", structured, NUMERIC + CATEGORICAL)]
    if name == "M2":
        engineered = make_pipeline(FunctionTransformer(engineered_features), DictVectorizer(),
                                   StandardScaler(with_mean=False))
        features.append(("engineered", engineered,
                         ["sensor_payload", "granted_permissions", "event_ts", "client_ua"]))
    return make_pipeline(ColumnTransformer(features), LogisticRegression(solver="liblinear", max_iter=1000))
