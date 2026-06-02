import numpy as np
from sklearn.linear_model import LogisticRegression

from logreg.regressor import LogisticRegressionModeller
from tests.generator import generate_dataframe
from logreg.dataframe import DataFrame

if __name__ == "__main__":


    np.random.seed(100)
    data = generate_dataframe(100_000, {"feature1": 0.5, "feature2": -0.3}, seed=100)

    data.print(formats={"feature1": ".3f", "target": ".0f"})

    regressor = LogisticRegressionModeller()
    model = regressor.fit_normal(data, "target")

    print()
    print(model.coefficients)
    print(model.normaliser)

    prob = model.predict(
        feature1 = 0,
        feature2 = 0
    )
    print(f"Predicted probability: {prob}")

    exit()

    regressor_sklearn = LogisticRegression()
    y = data.get("target")
    X = data.copy().drop("target").get_array()
    result_sklearn = regressor_sklearn.fit(X, y)
    print(result_sklearn.coef_, result_sklearn.intercept_)
