"""Request / response contracts (validated by pydantic, published in OpenAPI)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetOpt = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """Raw customer profile - same fields as the training dataset."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    )

    customerID: str | None = Field(default=None, description="Optional business identifier")
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOpt
    OnlineBackup: InternetOpt
    DeviceProtection: InternetOpt
    TechSupport: InternetOpt
    StreamingTV: InternetOpt
    StreamingMovies: InternetOpt
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: float | None = Field(default=None, ge=0, le=60_000)


class _Out(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class Prediction(_Out):
    request_id: str
    customerID: str | None
    churn_probability: float
    churn: bool
    risk_level: Literal["low", "medium", "high"]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class BatchResponse(_Out):
    predictions: list[Prediction]
    model_version: str


class Feedback(BaseModel):
    request_id: str
    actual: int = Field(ge=0, le=1, description="1 if the customer actually churned")


class HealthResponse(_Out):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    environment: str
