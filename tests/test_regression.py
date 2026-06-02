from .generator import generate_dataframe
from logreg.regressor import LogisticRegressionModeller
from sklearn.linear_model import LogisticRegression

import pytest
parametrise = pytest.mark.parametrize

SEEDS = [200,300]

@parametrise("seed", [200, 300])
def test_regression(seed:int):
    data = generate_dataframe(10_000, {"feature1": 0.5, "feature2": -0.3}, seed=seed)

    regressor = LogisticRegressionModeller(learning_rate=0.01)
    result = regressor.fit(data, "target")

    assert abs(result["feature1"] - 0.5) < 0.1
    assert abs(result["feature2"] + 0.3) < 0.1
    assert abs(result["__const__"]) < 0.1


@parametrise("seed", [200, 300])
def test_regression_sklearn(seed:int):
    data = generate_dataframe(10_000, {"feature1": 0.5, "feature2": -0.3}, seed=seed)

    regressor = LogisticRegressionModeller(learning_rate=0.01)
    result = regressor.fit(data, "target")

    regressor_sklearn = LogisticRegression()
    y = data.get("target")
    X = data.copy().drop("target").get_array()
    result_sklearn = regressor_sklearn.fit(X, y)
    coefs = result_sklearn.coef_[0]
    intercept = result_sklearn.intercept_[0]


    assert abs(result["feature1"] - coefs[0]) < 0.1
    assert abs(result["feature2"] - coefs[1]) < 0.1
    assert abs(result["__const__"] - intercept[0]) < 0.1

