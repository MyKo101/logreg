
import numpy as np

from logreg.dataframe import DataFrame


def generate_dataframe(n_samples: int, coefficients:dict[str,float],seed:int=100) -> DataFrame:
    np.random.seed(seed)
    n_features = len(coefficients)
    X = np.random.rand(n_samples, n_features)
    lin = X @ np.array(list(coefficients.values()))
    prob = 1 / (1 + np.exp(-lin))
    y = (np.random.rand(n_samples) < prob).astype(int)
    columns = [f"feature{i+1}" for i in range(n_features)] + ["target"]
    data = np.hstack((X, y.reshape(-1, 1)))
    return DataFrame(data, columns)
