from logreg import dummy
from logreg.dataframe import DataFrame
from logreg.regressor import LogisticRegressionModeller
import numpy as np
from sklearn.linear_model import LogisticRegression

def generate(n_samples: int, coefficients:dict[str,float]) -> DataFrame:
    const = coefficients.pop("__const__", 0.0)

    n_features = len(coefficients)
    X = np.random.rand(n_samples, n_features)
    lin = X @ np.array(list(coefficients.values())) + const
    prob = 1 / (1 + np.exp(-lin))
    y = (np.random.rand(n_samples) < prob).astype(int)
    columns = [f"feature{i+1}" for i in range(n_features)] + ["target"]
    data = np.hstack((X, y.reshape(-1, 1)))
    return DataFrame(data, columns)

if __name__ == "__main__":
    np.random.seed(100)
    data = generate(100_000, {"feature1": 0.5, "feature2": -0.3})

    data.print(formats={"feature1":".3f","target":".0f"})

    regressor = LogisticRegressionModeller(learning_rate=1)
    result = regressor.fit(data, "target")

    print()
    print(result)

    regressor_sklearn = LogisticRegression()
    y = data.get("target")
    X = data.copy().drop("target").get_array()
    result_sklearn = regressor_sklearn.fit(X, y)
    print(result_sklearn.coef_, result_sklearn.intercept_)