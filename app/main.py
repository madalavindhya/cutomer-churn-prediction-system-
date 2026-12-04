"""FastAPI application for customer churn predictions."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.config import APP_NAME, APP_VERSION, MODEL_PATH
from app.predictor import ChurnPredictor
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        application.state.predictor = ChurnPredictor.from_path(MODEL_PATH)
        application.state.model_error = None
    except Exception as error:
        application.state.predictor = None
        application.state.model_error = str(error)
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)


def get_predictor(request: Request) -> ChurnPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Prediction model is unavailable")
    return predictor


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    predictor = getattr(request.app.state, "predictor", None)
    return {
        "status": "ok" if predictor is not None else "degraded",
        "model_loaded": predictor is not None,
        "model_name": predictor.model_name if predictor is not None else None,
        "version": predictor.version if predictor is not None else APP_VERSION,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, request: Request) -> dict[str, object]:
    predictor = get_predictor(request)
    customer_data = customer.model_dump(exclude={"customer_id"})
    return predictor.predict([customer_data])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest, request: Request) -> dict[str, object]:
    predictor = get_predictor(request)
    customers = [
        customer.model_dump(exclude={"customer_id"}) for customer in payload.customers
    ]
    return {"predictions": predictor.predict(customers)}