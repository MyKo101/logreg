# logreg

A lightweight logistic regression package built from scratch with NumPy.

The package provides:

- A simple DataFrame-like structure for tabular data.
- Logistic regression training with gradient descent.
- Optional feature normalization during training.
- Probability prediction for binary classification.

## Installation

Install in editable mode (from the project root):

```bash
pip install -e .
```

If you use `uv`:

```bash
uv sync
```

## Quick Start

```python
import numpy as np

from logreg import DataFrame, LogisticRegressionModeller

# Create data: two features and one binary target
data = DataFrame(
	data=np.array([
		[0.10, 0.80, 0],
		[0.90, 0.20, 1],
		[0.70, 0.40, 1],
		[0.20, 0.90, 0],
	], dtype=float),
	columns=["feature1", "feature2", "target"],
)

model = LogisticRegressionModeller().fit(data, "target")

prob = model.predict(feature1=0.6, feature2=0.3)
print(f"Predicted probability: {prob:.4f}")
print("Learned coefficients:", model.coefficients)
```

## Reading Data From CSV

```python
from logreg import DataFrame, LogisticRegressionModeller

df = DataFrame.read_csv("data.csv")
model = LogisticRegressionModeller().fit(df, "target")
```

Notes:

- Non-numeric columns are automatically one-hot encoded.
- Feature names produced by encoding follow the pattern `column$value`.

## Training API

Create a model trainer:

```python
from logreg import LogisticRegressionModeller

regressor = LogisticRegressionModeller(
	init_learning_rate=1.0,
	decay_rate=0.001,
	max_iterations=10_000,
)
```

Train without normalization:

```python
model = regressor.fit(df, "target")
```

Train with normalization:

```python
model = regressor.fit_normal(df, "target")
```

When `fit_normal` is used, normalization statistics are stored in
`model.normaliser`, and the same transformation is automatically applied
during `predict(...)`.

## Prediction

The model returns a probability in the range `[0, 1]`.

```python
probability = model.predict(feature1=0.5, feature2=0.1)
label = int(probability >= 0.5)
```

Important:

- You must provide all feature arguments expected by the model.
- Missing features raise a `ValueError`.

## DataFrame Helpers

Available utilities include:

- `DataFrame.read_csv(path)`
- `df.copy()`
- `df.get(column_name)`
- `df.drop(column_name)`
- `df.add(column_name, values)`
- `df.names()`
- `df.get_array()`
- `df.head(n)`
- `df.print(rows=10, formats=None)`

## Running Tests

Install test dependencies on the `testing` branch (see below):

```bash
uv sync --group testing
uv run pytest -q
```

Or with pip/venv:

```bash
pip install pytest scikit-learn
pytest -q
```

## Running Api

Install api dependencies on the `api` branch (see below):

```bash
uv sync --group api
uv run uvicorn api:app
```

And to test it:
```bash
uv run test.py
```



## Branches

The repository consists of three branches.

* Branch 1 - main: Contains the main content of the logistic regression algorithm and has the dependency only on numpy
* Branch 2 - testing: A branch to test the logistic regression algorithm, including dependency on the scikit-learn package for comparison
* Branch 3 - api: A branch to load the Raisin Data and build an api