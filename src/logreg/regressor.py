import numpy as np

from .dataframe import DataFrame
from .utils import sigmoid

from typing import TypedDict

import warnings

class CoefficientIterationDict(TypedDict):
    coefficients: np.ndarray
    loss: float

class LogisticRegressionModeller:
    init_learning_rate:float
    decay_rate:float
    max_iterations:int

    def __init__(self, init_learning_rate: float = 1, decay_rate: float = 0.001, max_iterations: int = 10000):
        self.init_learning_rate = init_learning_rate
        self.decay_rate = decay_rate
        self.max_iterations = max_iterations

    def fit(self, X: DataFrame, independent_variable:str):
        y = X.get(independent_variable)
        X_copy = X.copy().drop(independent_variable)
        columns = X_copy.names()
        x = X_copy.get_array()
        x = np.hstack((x, np.ones((x.shape[0], 1))))  # Add intercept term

        current_coefficients = np.zeros(x.shape[1])
        current_loss = float('inf')
        accuracy_iteration = 1

        
        for _ in range(self.max_iterations):  
            learning_rate = self.init_learning_rate*np.exp(-self.decay_rate*accuracy_iteration)
            iteration_result = self.iterate(x,y,learning_rate,current_coefficients)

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
        return {
            columns[i]: float(current_coefficients[i]) for i in range(len(columns))
        }
        
    def iterate(self,x:np.ndarray,
                y:np.ndarray,
                learning_rate:float,
                coefficients:np.ndarray
                ) -> CoefficientIterationDict:
        z = x@coefficients
        predictions = sigmoid(z)
        errors = predictions - y
        gradient = x.T @ errors / len(y)

        new_coefficients = coefficients- learning_rate * gradient
        loss = -np.mean(
            y * np.log(predictions) + 
            (1 - y) * np.log(1 - predictions)
            )

        return {
            "coefficients":new_coefficients,
            "loss": loss
        }
    