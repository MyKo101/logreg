import numpy as np
from sklearn.linear_model import LogisticRegression

from logreg.regressor import LogisticRegressionModeller
from tests.generator import generate_dataframe
from logreg.dataframe import DataFrame

if __name__ == "__main__":


    np.random.seed(100)
    data = generate_dataframe(100_000, {"feature1": 0.5, "feature2": -0.3}, seed=100)

    data.print(formats={"feature1": ".3f", "target": ".0f"})

    exit()
    regressor = LogisticRegressionModeller()
    result = regressor.fit(data, "target")

    print()
    print(result)

    regressor_sklearn = LogisticRegression()
    y = data.get("target")
    X = data.copy().drop("target").get_array()
    result_sklearn = regressor_sklearn.fit(X, y)
    print(result_sklearn.coef_, result_sklearn.intercept_)
