from dataclasses import dataclass
from pydantic import BaseModel, Field


# Existing
class ModelOptions(BaseModel):
    test_size: float
    random_state: int
    features: list[str]


# Stress test: nested Pydantic model
class NotificationConfig(BaseModel):
    enabled: bool
    email: str

class ReportingConfig(BaseModel):
    output_format: str
    precision: int = Field(ge=1, le=10)
    notification: NotificationConfig  # nested model


# Stress test: dataclass
@dataclass
class EvaluationConfig:
    metric: str
    threshold: float
    log_results: bool
