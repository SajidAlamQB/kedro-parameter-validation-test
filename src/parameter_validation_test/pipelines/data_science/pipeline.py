from kedro.pipeline import Node, Pipeline

from .nodes import (
    evaluate_model,
    split_data,
    train_model,
    log_options,
    log_reporting_config,
    log_evaluation_config,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=split_data,
                inputs=["model_input_table", "params:model_options.test_size"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
            ),
            Node(
                func=log_options,
                inputs=["params:model_options"],
                outputs=None,
                name="log_options_node",
            ),
            Node(
                func=log_reporting_config,
                inputs=["params:reporting_config"],
                outputs=None,
                name="log_reporting_config_node",
            ),
            Node(
                func=log_evaluation_config,
                inputs=["params:evaluation_config"],
                outputs=None,
                name="log_evaluation_config_node",
            ),
            Node(
                func=train_model,
                inputs=["X_train", "y_train"],
                outputs="regressor",
                name="train_model_node",
            ),
            Node(
                func=evaluate_model,
                inputs=["regressor", "X_test", "y_test"],
                outputs=None,
                name="evaluate_model_node",
            ),
        ]
    )
