import logging

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import max_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from .models import ModelOptions, ReportingConfig, EvaluationConfig


def split_data(data: pd.DataFrame, test_size: float) -> tuple:
    X = data[["engines", "passenger_capacity", "crew", "d_check_complete",
              "moon_clearance_complete", "iata_approved", "company_rating",
              "review_scores_rating"]]
    y = data["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=3
    )
    return X_train, X_test, y_train, y_test


def log_options(options: ModelOptions) -> None:
    print(f"Using options: {options}")


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Trains the linear regression model.

    Args:
        X_train: Training data of independent features.
        y_train: Training data for price.

    Returns:
        Trained model.
    """
    regressor = LinearRegression()
    regressor.fit(X_train, y_train)
    return regressor


def evaluate_model(
    regressor: LinearRegression, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Calculates and logs the coefficient of determination.

    Args:
        regressor: Trained model.
        X_test: Testing data of independent features.
        y_test: Testing data for price.
    """
    y_pred = regressor.predict(X_test)
    score = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    me = max_error(y_test, y_pred)
    logger = logging.getLogger(__name__)
    logger.info("Model has a coefficient R^2 of %.3f on test data.", score)
    return {"r2_score": score, "mae": mae, "max_error": me}


def log_reporting_config(config: ReportingConfig) -> None:
    """Stress test: nested Pydantic model."""
    print(f"Reporting: format={config.output_format}, precision={config.precision}")
    print(f"Notification: enabled={config.notification.enabled}, email={config.notification.email}")



def log_evaluation_config(config: EvaluationConfig) -> None:
    """Stress test: dataclass parameter."""
    print(f"Evaluation: metric={config.metric}, threshold={config.threshold}")