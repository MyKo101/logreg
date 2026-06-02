"""Module for generating synthetic datasets for testing."""

import numpy as np

from logreg.dataframe import DataFrame


def generate_dataframe(
    n_samples: int,
    coefficients: dict[str, float],
    seed: int = 100,
) -> DataFrame:
    """
    Generate a synthetic dataset for logistic regression testing.

    Args:
        n_samples (int): The number of samples to generate.
        coefficients (dict[str, float]): A dictionary mapping feature names to their
            corresponding coefficients. An optional "__const__" key can be included
            to specify the intercept term.
        seed (int): The random seed for reproducibility.

    Returns:
        DataFrame: A DataFrame containing the generated dataset, with feature columns
            and a "target" column representing the binary target variable.

    """
    const = coefficients.pop("__const__", 0)
    rng = np.random.default_rng(seed)
    n_features = len(coefficients)
    x = rng.random((n_samples, n_features))
    lin = x @ np.array(list(coefficients.values())) + const
    prob = 1 / (1 + np.exp(-lin))
    y = (rng.random(n_samples) < prob).astype(int)
    columns = [*coefficients.keys(), "target"]
    data = np.hstack((x, y.reshape(-1, 1)))
    return DataFrame(data, columns)
