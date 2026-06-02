import numpy as np

from .dataframe import DataFrame
from .utils import sigmoid

class LogisticRegressionModeller:
    learning_rate:float

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def fit(self, X: DataFrame, independent_variable:str):
        y = X.get(independent_variable)
        X_copy = X.copy().drop(independent_variable)
        columns = X_copy.names()
        x = X_copy.get_array()
        x = np.hstack((x, np.ones((x.shape[0], 1))))  # Add intercept term
        print(y)
        print(x)
        old_coefficients = np.zeros(x.shape[1])
        print(f"0: {old_coefficients}")
        for i in range(10000):  # Number of iterations
            new_coefficients = self.iterate(x,y,old_coefficients)
            diff = new_coefficients - old_coefficients
            diff_norm = np.linalg.norm(diff)
            print(f"{i+1:>6}: {new_coefficients} => {diff} # {diff_norm:>.6f}")
            if np.allclose(new_coefficients, old_coefficients, atol=1e-6):
                break


            old_coefficients = new_coefficients

        columns.append("__const__")
        return {
            columns[i]: float(new_coefficients[i]) for i in range(len(columns))
        }
        
        


    def iterate(self,x:np.ndarray,y:np.ndarray,coefficients:np.ndarray) -> np.ndarray:
        z = x@coefficients
        predictions = sigmoid(z)
        errors = predictions - y
        gradient = x.T @ errors / len(y)
        return coefficients - self.learning_rate*gradient
    