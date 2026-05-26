import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bus_dwell_times_654.csv"
ROUTE_NAMES_PATH = BASE_DIR / "data" / "route_names.csv"
STOP_NAMES_PATH = BASE_DIR / "data" / "stop_names.csv"
MODEL_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
REGRESSION_PIPELINE_PATH = MODEL_DIR / "regression_pipeline.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
LSTM_MODEL_PATH = MODEL_DIR / "lstm_model.h5"

FEATURE_COLUMNS = [
    "trip_id",
    "deviceid",
    "direction",
    "bus_stop",
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year",
]

class PredictionRequest(BaseModel):
    route_key: Optional[str] = None
    trip_id: Optional[int] = None
    deviceid: Optional[int] = None
    direction: Optional[int] = Field(default=None, ge=1, le=2)
    bus_stop: int
    date: Optional[date] = None
    model: str = "regression"


app = FastAPI(title="Bus Arrival Time Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def route_key(trip_id: int, deviceid: int, direction: int) -> str:
    return f"{trip_id}:{deviceid}:{direction}"


def parse_route_key(value: str) -> Dict[str, int]:
    try:
        trip_id, deviceid, direction = value.split(":")
        return {
            "trip_id": int(trip_id),
            "deviceid": int(deviceid),
            "direction": int(direction),
        }
    except (AttributeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid route selection.") from exc


def seconds_to_hhmmss(seconds: float) -> str:
    seconds = int(round(seconds)) % 86400
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def hhmmss_to_seconds(value: Any) -> Optional[int]:
    if pd.isna(value):
        return None
    try:
        parsed = pd.to_timedelta(str(value))
    except ValueError:
        return None
    return int(parsed.total_seconds()) % 86400


@lru_cache(maxsize=1)
def route_name_lookup() -> Dict[int, str]:
    if not ROUTE_NAMES_PATH.exists():
        return {}

    df = pd.read_csv(ROUTE_NAMES_PATH)
    required_columns = {"trip_id", "route_name"}
    if not required_columns.issubset(df.columns):
        return {}

    lookup: Dict[int, str] = {}
    df = df.dropna(subset=["trip_id", "route_name"])
    for row in df.itertuples(index=False):
        lookup[int(row.trip_id)] = str(row.route_name).strip()
    return lookup


@lru_cache(maxsize=1)
def stop_name_lookup() -> Dict[int, str]:
    if not STOP_NAMES_PATH.exists():
        return {}

    df = pd.read_csv(STOP_NAMES_PATH)
    required_columns = {"bus_stop", "stop_name"}
    if not required_columns.issubset(df.columns):
        return {}

    df = df.dropna(subset=["bus_stop", "stop_name"])
    lookup: Dict[int, str] = {}
    for row in df.itertuples(index=False):
        lookup[int(row.bus_stop)] = str(row.stop_name).strip()
    return lookup


def route_label(trip_id: int, deviceid: int, direction: int) -> str:
    name = route_display_name(trip_id, deviceid, direction)
    return name


def route_display_name(trip_id: int, deviceid: int, direction: int) -> str:
    return route_name_lookup().get(trip_id, f"Route {trip_id}")


def stop_label(trip_id: int, deviceid: int, direction: int, bus_stop: int) -> str:
    return stop_name_lookup().get(bus_stop, f"Stop {bus_stop}")


@lru_cache(maxsize=1)
def schedule_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        usecols=["trip_id", "deviceid", "direction", "bus_stop", "date", "arrival_time"],
    )
    df = df.dropna(subset=["trip_id", "deviceid", "direction", "bus_stop", "date"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["arrival_seconds"] = df["arrival_time"].map(hhmmss_to_seconds)
    return df


@lru_cache(maxsize=1)
def route_options() -> List[Dict[str, Any]]:
    df = schedule_data()
    grouped = (
        df.groupby(["trip_id", "deviceid", "direction"], as_index=False)
        .agg(
            stops=("bus_stop", "nunique"),
            observations=("bus_stop", "size"),
            first_seen=("date", "min"),
            last_seen=("date", "max"),
        )
        .sort_values(["trip_id", "deviceid", "direction"])
    )

    routes: List[Dict[str, Any]] = []
    for row in grouped.itertuples(index=False):
        routes.append(
            {
                "key": route_key(int(row.trip_id), int(row.deviceid), int(row.direction)),
                "trip_id": int(row.trip_id),
                "deviceid": int(row.deviceid),
                "direction": int(row.direction),
                "route_name": route_display_name(int(row.trip_id), int(row.deviceid), int(row.direction)),
                "bus_label": f"Vehicle {int(row.deviceid)}",
                "direction_label": f"Direction {int(row.direction)}",
                "label": route_label(int(row.trip_id), int(row.deviceid), int(row.direction)),
                "stops": int(row.stops),
                "observations": int(row.observations),
                "first_seen": row.first_seen.date().isoformat(),
                "last_seen": row.last_seen.date().isoformat(),
            }
        )
    return routes


@lru_cache(maxsize=1)
def regression_pipeline():
    if not REGRESSION_PIPELINE_PATH.exists():
        raise FileNotFoundError("Regression model file is missing.")
    return joblib.load(REGRESSION_PIPELINE_PATH)


@lru_cache(maxsize=1)
def lstm_assets():
    if not PREPROCESSOR_PATH.exists() or not LSTM_MODEL_PATH.exists():
        raise FileNotFoundError("LSTM model files are missing.")
    import tensorflow as tf

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = tf.keras.models.load_model(LSTM_MODEL_PATH)
    return preprocessor, model


def build_features(payload: PredictionRequest, route_fields: Dict[str, int]) -> pd.DataFrame:
    selected_date_value = payload.date or default_date_for_route(route_fields)
    selected_date = pd.to_datetime(selected_date_value.isoformat(), errors="coerce")
    if pd.isna(selected_date):
        raise HTTPException(status_code=400, detail="Invalid date.")

    df = pd.DataFrame(
        [
            {
                "trip_id": route_fields["trip_id"],
                "deviceid": route_fields["deviceid"],
                "direction": route_fields["direction"],
                "bus_stop": payload.bus_stop,
                "date": selected_date,
            }
        ]
    )
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    return df[FEATURE_COLUMNS]


def default_date_for_route(route_fields: Dict[str, int]) -> date:
    df = schedule_data()
    filtered = df[
        (df["trip_id"] == route_fields["trip_id"])
        & (df["deviceid"] == route_fields["deviceid"])
        & (df["direction"] == route_fields["direction"])
    ]
    if filtered.empty:
        return df["date"].min().date()
    return filtered["date"].min().date()


def predict_with_models(features: pd.DataFrame, model_choice: str) -> List[Dict[str, Any]]:
    if model_choice not in {"regression", "lstm", "all"}:
        raise HTTPException(status_code=400, detail="Model must be regression, lstm, or all.")

    predictions: List[Dict[str, Any]] = []
    if model_choice in {"regression", "all"}:
        seconds = float(regression_pipeline().predict(features)[0])
        predictions.append(
            {
                "model": "regression",
                "seconds_since_midnight": round(seconds, 1),
                "time": seconds_to_hhmmss(seconds),
            }
        )

    if model_choice in {"lstm", "all"}:
        preprocessor, model = lstm_assets()
        transformed = preprocessor.transform(features).astype("float32")
        transformed = transformed.reshape(1, 1, transformed.shape[1])
        seconds = float(model.predict(transformed, verbose=0)[0, 0])
        predictions.append(
            {
                "model": "lstm",
                "seconds_since_midnight": round(seconds, 1),
                "time": seconds_to_hhmmss(seconds),
            }
        )

    return predictions


def route_fields_from_payload(payload: PredictionRequest) -> Dict[str, int]:
    if payload.route_key:
        return parse_route_key(payload.route_key)
    if payload.trip_id is None or payload.deviceid is None or payload.direction is None:
        raise HTTPException(status_code=400, detail="Select a route or provide trip_id, deviceid, and direction.")
    return {
        "trip_id": int(payload.trip_id),
        "deviceid": int(payload.deviceid),
        "direction": int(payload.direction),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/options")
def options() -> Dict[str, Any]:
    df = schedule_data()
    return {
        "routes": route_options(),
        "models": [
            {"value": "regression", "label": "Regression"},
            {"value": "lstm", "label": "LSTM"},
            {"value": "all", "label": "Average both"},
        ],
        "date_range": {
            "min": df["date"].min().date().isoformat(),
            "max": df["date"].max().date().isoformat(),
        },
    }


@app.get("/api/stops")
def stops(route_key_value: str = Query(..., alias="route_key")) -> Dict[str, Any]:
    fields = parse_route_key(route_key_value)
    df = schedule_data()
    filtered = df[
        (df["trip_id"] == fields["trip_id"])
        & (df["deviceid"] == fields["deviceid"])
        & (df["direction"] == fields["direction"])
    ]
    if filtered.empty:
        raise HTTPException(status_code=404, detail="No stops found for this route.")

    grouped = (
        filtered.groupby("bus_stop", as_index=False)
        .agg(
            observations=("bus_stop", "size"),
            typical_seconds=("arrival_seconds", "median"),
        )
        .sort_values(["typical_seconds", "bus_stop"])
    )

    stop_options = []
    for row in grouped.itertuples(index=False):
        typical_seconds = None if pd.isna(row.typical_seconds) else float(row.typical_seconds)
        stop_options.append(
            {
                "bus_stop": int(row.bus_stop),
                "label": stop_label(
                    fields["trip_id"],
                    fields["deviceid"],
                    fields["direction"],
                    int(row.bus_stop),
                ),
                "observations": int(row.observations),
            }
        )

    return {"stops": stop_options}


@app.post("/api/predict")
def predict(payload: PredictionRequest) -> Dict[str, Any]:
    fields = route_fields_from_payload(payload)
    features = build_features(payload, fields)
    model_predictions = predict_with_models(features, payload.model)
    predicted_seconds = float(np.mean([item["seconds_since_midnight"] for item in model_predictions]))
    prediction_date = payload.date or default_date_for_route(fields)

    return {
        "input": {
            **fields,
            "bus_stop": payload.bus_stop,
            "date": prediction_date.isoformat(),
            "model": payload.model,
        },
        "prediction": {
            "seconds_since_midnight": round(predicted_seconds, 1),
            "time": seconds_to_hhmmss(predicted_seconds),
        },
        "model_predictions": model_predictions,
    }
