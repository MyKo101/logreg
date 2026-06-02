from logreg import dummy
from logreg.dataframe import DataFrame
from logreg.regressor import LogisticRegressionModeller
import numpy as np

def generate(n_samples: int, coefficients:dict[str,float]) -> DataFrame:
    n_features = len(coefficients)
    X = np.random.rand(n_samples, n_features)
    lin = X @ np.array(list(coefficients.values()))
    prob = 1 / (1 + np.exp(-lin))
    y = (np.random.rand(n_samples) < prob).astype(int)
    columns = [f"feature{i+1}" for i in range(n_features)] + ["target"]
    data = np.hstack((X, y.reshape(-1, 1)))
    return DataFrame(data, columns)

if __name__ == "__main__":
    np.random.seed(100)
    data = generate(10, {"feature1": 0.5, "feature2": -0.3})

    data.print(formats={"feature1":".3f","target":".0f"})

    regressor = LogisticRegressionModeller(learning_rate=0.01)
    result = regressor.fit(data, "target")

    print()
    print(result)