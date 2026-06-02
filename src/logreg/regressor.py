"""Module to perform the regression algorithm."""

import warnings
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from .utils.maths import sigmoid

if TYPE_CHECKING:
    from .dataframe import DataFrame


class CoefficientIterationDict(TypedDict):
    """Class to store results of a single iteration of coefficient updates."""

    coefficients: np.ndarray
    loss: float


class LogisticRegressionModeller:
    """Class to perform logistic regression using gradient descent."""

    init_learning_rate: float
    decay_rate: float
    max_iterations: int

    def __init__(
        self,
        init_learning_rate: float = 1,
        decay_rate: float = 0.001,
        max_iterations: int = 10000,
    ) -> None:
        """
        Initializes the Logistic Regression Modeller.

        Args:
            init_learning_rate (float): The initial learning rate for gradient descent.
            decay_rate (float): The rate that the learning rate decays over iterations.
            max_iterations (int): The maximum number of iterations to during training.

        Returns:
            None

        """
        self.init_learning_rate = init_learning_rate
        self.decay_rate = decay_rate
        self.max_iterations = max_iterations

    def fit(self, df: DataFrame, independent_variable: str) -> dict[str, float]:
        """
        Fits the logistic regression model to the provided data.

        Args:
            df (DataFrame): The input data containing features and the target variable.
            independent_variable (str): The name of the target column in the DataFrame.

        Returns:
            dict: A dictionary mapping column names to their corresponding coefficients.

        """
        y = df.get(independent_variable)
        df_copy = df.copy().drop(independent_variable)
        columns = df_copy.names()
        x = df_copy.get_array()
        x = np.hstack((x, np.ones((x.shape[0], 1))))  # Add intercept term

        current_coefficients = np.zeros(x.shape[1])
        current_loss = float("inf")
        accuracy_iteration = 1

        for _ in range(self.max_iterations):
            learning_rate = self.init_learning_rate * np.exp(
                -self.decay_rate * accuracy_iteration,
            )
            iteration_result = self.iterate(x, y, learning_rate, current_coefficients)

            next_coefficients = iteration_result["coefficients"]
            next_loss = iteration_result["loss"]

            if next_loss < current_loss:
                accuracy_iteration += 1

            if np.allclose(next_coefficients, current_coefficients, atol=1e-6):
                break

            current_coefficients = next_coefficients
        else:
            warnings.warn("Maximum iterations reached without convergence.")

        columns.append("__const__")
        return {columns[i]: float(current_coefficients[i]) for i in range(len(columns))}

    def iterate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        learning_rate: float,
        coefficients: np.ndarray,
    ) -> CoefficientIterationDict:
        """
        Performs a single iteration of gradient descent for logistic regression.

        Args:
            x (np.ndarray): The input feature matrix.
            y (np.ndarray): The target variable vector.
            learning_rate (float): The learning rate for this iteration.
            coefficients (np.ndarray): The current coefficients of the model.

        Returns:
            CoefficientIterationDict:
                A dictionary containing the updated coefficients and the
                loss for this iteration.

        """
        z = x @ coefficients
        predictions = sigmoid(z)
        errors = predictions - y
        gradient = x.T @ errors / len(y)

        new_coefficients = coefficients - learning_rate * gradient
        loss = -np.mean(
            y * np.log(predictions) + (1 - y) * np.log(1 - predictions),
        )

        return {
            "coefficients": new_coefficients,
            "loss": loss,
        }
