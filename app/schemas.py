"""Request and response models for the prediction API."""

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str | None = None
    tenure_months: float | None = Field(..., ge=0, le=120)
    monthly_charges_inr: float | None = Field(..., ge=0)
    total_charges_inr: float | None = Field(..., ge=0)
    contract_type: str | None = Field(...)
    internet_service: str | None = Field(...)
    phone_service: str | None = Field(...)
    tech_support: str | None = Field(...)
    streaming_service: str | None = Field(...)
    payment_method: str | None = Field(...)
    support_calls_last_90_days: int | None = Field(..., ge=0, le=90)
    late_payments_last_6_months: int | None = Field(..., ge=0, le=6)


class PredictionResponse(BaseModel):
    prediction: str
    churn_probability: float = Field(ge=0, le=1)
    risk_category: str


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]