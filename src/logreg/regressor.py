"""Module to perform the regression algorithm."""

import json
import warnings
from pathlib import Path
from typing import TypedDict

import numpy as np

from .dataframe import DataFrame
from .utils.maths import sigmoid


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
        Initialise the Logistic Regression Modeller.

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

    def fit(self, df: DataFrame, independent_variable: str) -> LogisticModel:
        """
        Fit the logistic regression model to the provided data.

        Args:
            df (DataFrame): The input data containing features and the target variable.
            independent_variable (str): The name of the target column in the DataFrame.

        Returns:
            LogisticModel: An instance of LogisticModel for prediction.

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
            warnings.warn(
                "Maximum iterations reached without convergence.",
                stacklevel=2,
            )

        columns.append("__const__")
        return LogisticModel(
            {columns[i]: float(current_coefficients[i]) for i in range(len(columns))},
        )

    def fit_normal(self, df: DataFrame, independent_variable: str) -> LogisticModel:
        """
        Fit the logistic regression model to the provided data after normalising.

        Args:
            df (DataFrame): The input data containing features and the target variable.
            independent_variable (str): The name of the target column in the DataFrame.

        Returns:
            LogisticModel: An instance of LogisticModel for prediction.

        """
        y = df.get(independent_variable)
        df_copy = df.copy().drop(independent_variable)
        columns = df_copy.names()
        x = df_copy.get_array()

        mean_arr = np.zeros(x.shape[1])
        std_arr = np.zeros(x.shape[1])
        for i, col in enumerate(x.T):
            mean = float(np.mean(col))
            std = float(np.std(col))
            mean_arr[i] = mean
            std_arr[i] = std

        x = (x - mean_arr) / std_arr

        df_updated = DataFrame(x, columns.copy())
        normaliser = {
            columns[i]: (float(mean_arr[i]), float(std_arr[i]))
            for i in range(len(columns))
        }

        df_updated.add(independent_variable, y)

        return self.fit(df_updated, independent_variable).set_normaliser(normaliser)

    def iterate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        learning_rate: float,
        coefficients: np.ndarray,
    ) -> CoefficientIterationDict:
        """
        Perform a single iteration of gradient descent for logistic regression.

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

        # Stable binary cross-entropy from logits: log(1 + exp(z)) - y*z
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z))

        return {
            "coefficients": new_coefficients,
            "loss": loss,
        }


class LogisticModel:
    """Logistic Regression Model class to store coefficients and make predictions."""

    coefficients: dict[str, float]
    normaliser: dict[str, tuple[float, float]] | None

    def __init__(
        self,
        coefficients: dict[str, float],
        normaliser: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """
        Initialise the LogisticModel with the given coefficients.

        Args:
            coefficients (dict): A dictionary mapping feature
                names to their coefficients.
            normaliser (dict, optional):
                A dictionary mapping feature names to their mean and standard deviation

        Returns:
            None

        """
        self.coefficients = coefficients
        self.normaliser = normaliser

    def set_normaliser(
        self,
        normaliser: dict[str, tuple[float, float]],
    ) -> LogisticModel:
        """
        Set the normaliser for the model.

        Args:
            normaliser (dict): A dictionary mapping feature names to
                their mean and standard deviation.

        Returns:
            LogisticModel: A new instance of LogisticModel with the normaliser set.

        """
        return LogisticModel(self.coefficients, normaliser)

    def predict(self, **kwargs: float) -> float:
        """
        Predict the probability of the positive class for the given input data.

        Args:
            kwargs (float): Keyword arguments mapping feature names to their values.

        Returns:
            float: The predicted probability of the positive class.

        """
        z = self.coefficients["__const__"]
        for feature, coef in self.coefficients.items():
            if feature == "__const__":
                continue
            if feature not in kwargs:
                err_txt = f"Feature '{feature}' is missing from input data."
                raise ValueError(err_txt)
            value = kwargs.get(feature, 0)
            if self.normaliser and feature in self.normaliser:
                mean, std = self.normaliser[feature]
                value = (value - mean) / std if std > 0 else 0
            z += coef * value
        return sigmoid(np.array([z]))[0]

    def dump(self, file_path: Path | str) -> None:
        """
        Dump the model coefficients to a JSON file.

        Args:
            file_path (str or Path): The path to the file where the model will be saved.

        Returns:
            None

        """
        file_path = Path(file_path)

        type DumpType = dict[str, dict[str, float] | dict[str, tuple[float, float]]]

        data: DumpType = {"coefficients": self.coefficients}
        if self.normaliser is not None:
            data["normaliser"] = self.normaliser

        with file_path.open("w") as f:
            json.dump(data, f, indent=4)

    @staticmethod
    def load(file_path: Path | str) -> LogisticModel:  # noqa:C901
        """
        Load a LogisticModel from a JSON file.

        Args:
            file_path (str or Path): The path to the file from which to load the model.

        Raises:
            TypeError: If the file is formatted incorrectly.

        Returns:
            LogisticModel: An instance of LogisticModel with the loaded specification.

        """
        err_txt = "Invalid model file format: "

        file_path = Path(file_path)
        with file_path.open("r") as f:
            data_raw = json.load(f)

        if not isinstance(data_raw, dict):
            err_txt += "expected a JSON object"
            raise TypeError(err_txt)

        if "coefficients" not in data_raw:
            err_txt += "missing 'coefficients' key."
            raise TypeError(err_txt)

        coefficients = data_raw["coefficients"]
        normaliser = data_raw.get("normaliser", None)

        if not isinstance(coefficients, dict):
            err_txt += "'coefficients' should be a dict."
            raise TypeError(err_txt)

        if normaliser is not None and not isinstance(normaliser, dict):
            err_txt += "'normaliser' should be a dict."
            raise TypeError(err_txt)

        if any((not isinstance(coef, (int, float))) for coef in coefficients.values()):
            err_txt += "all coefficients should be numbers."
            raise TypeError(err_txt)
        if any((not isinstance(k, str)) for k in coefficients):
            err_txt += "all coefficient keys should be strings."
            raise TypeError(err_txt)

        coef_typed = {str(k): float(v) for k, v in coefficients.items()}

        normaliser_typed: dict[str, tuple[float, float]] | None = None
        if normaliser is not None:
            if not isinstance(normaliser, dict):
                err_txt += "'normaliser' should be a dict."
                raise TypeError(err_txt)

            if any((not isinstance(k, str)) for k in normaliser):
                err_txt += "all normaliser keys should be strings."
                raise TypeError(err_txt)

            if any(
                not (
                    isinstance(v, list)
                    and len(v) == 2  # noqa: PLR2004
                    and all(isinstance(i, (int, float)) for i in v)
                )
                for v in normaliser.values()
            ):
                err_txt += "all normaliser values should be lists of two numbers."
                raise TypeError(err_txt)

            normaliser_typed = {
                str(k): (float(v[0]), float(v[1])) for k, v in normaliser.items()
            }

        return LogisticModel(coef_typed, normaliser_typed)
