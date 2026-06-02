from typing import TypedDict

import pytest
from sklearn.linear_model import LogisticRegression

from logreg.regressor import LogisticRegressionModeller

from .generator import generate_dataframe

parametrise = pytest.mark.parametrize

SEEDS = [100,200,300,400]

COEFF_COMBOS = [
    {"feature1":0.5, "feature2":-0.3},
    {"feature1":-1, "feature2":0.8},
    {"feature1":0.5, "feature2":-0.3,"__const__":0.4},
    {"feature1":-0.25, "feature2":0.6,"__const__":-0.4},
    {"feature1":0.5,"feature2":0.5,"feature3":0.5,"feature4":0.5,"feature5":0.5},
]

class ParameterDict(TypedDict):
    seed: int
    coefficients: dict[str,float]

TEST_PARAMS:list[ParameterDict] = [
    {"seed":seed, "coefficients": coeffs} for seed in SEEDS for coeffs in COEFF_COMBOS
]

@parametrise("params", TEST_PARAMS)
def test_regression(params: ParameterDict):
    data = generate_dataframe(10_000, params["coefficients"], seed=params["seed"])

    regressor = LogisticRegressionModeller()
    result = regressor.fit(data, "target")

    sklearn_regressor = LogisticRegression()
    sklearn_result = sklearn_regressor.fit(
        data.copy().drop("target").get_array(),
        data.get("target"),
    )

    sklearn_coefficients = {
        f"feature{i+1}": sklearn_result.coef_[0][i] for i in range(sklearn_result.coef_.shape[1])
    }
    sklearn_coefficients["__const__"] = sklearn_result.intercept_[0]

    for key in params["coefficients"]:
        regressor_coef = result[key]
        sklearn_coef = sklearn_coefficients[key]
        true_coef = params["coefficients"][key]

        sklearn_diff = abs(sklearn_coef - regressor_coef)
        true_diff = abs(true_coef - regressor_coef)

        assert true_diff < 0.1 or sklearn_diff < 0.1
