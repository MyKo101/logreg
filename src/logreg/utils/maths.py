"""Mathematical utility function(s) for the logreg module."""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Applies the sigmoid function element-wise to the input array.

    Args:
        x (np.ndarray): The input array to which the sigmoid function will be applied.

    Returns:
        np.ndarray: An array where the sigmoid function has been
            applied to each element of the input array.

    """
    return 1 / (1 + np.exp(-x))
