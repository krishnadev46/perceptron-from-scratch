# Perceptron From Scratch

A simple implementation of the **Perceptron algorithm** built from scratch using only NumPy, applied to a synthetic binary classification problem. The notebook trains the model, then plots the learned decision boundary on top of the data.

## Overview

The Perceptron is one of the earliest and simplest neural network models: a single neuron that learns a linear decision boundary to separate two classes. This project walks through the whole process step by step:

1. Generate a linearly separable 2D dataset with scikit-learn's `make_classification`
2. Visualize the data points with Matplotlib
3. Implement the perceptron learning rule from scratch
4. Compute the slope and intercept of the decision boundary
5. Plot the boundary over the data

## How It Works

For each training step, a random sample is picked and the weights are updated using the perceptron rule:

```
w = w + lr * (y - y_hat) * x
```

- **Activation:** step function (`1` if `z > 0`, else `0`)
- **Bias:** handled by prepending a column of ones to `X`
- **Learning rate:** `0.1`
- **Iterations:** `1000` (random sample per iteration)

The decision boundary is a line, derived from the learned weights:

```
m = -w1 / w2        (slope)
b = -bias / w2      (intercept)
```

## Project Structure

```
.
├── perceptron_classification.ipynb   # Main notebook
├── requirements.txt                  # Python dependencies
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/perceptron-from-scratch.git
cd perceptron-from-scratch
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook perceptron_classification.ipynb
```

## Tech Stack

- Python 3
- NumPy
- Matplotlib
- scikit-learn (used only to generate the dataset)
- Jupyter Notebook

## Possible Improvements

- Stop training when there are no misclassified points, instead of a fixed number of iterations
- Replace the hardcoded sample range (`randint(0, 100)`) with `X.shape[0]`
- Track the number of errors per epoch and plot the learning curve
- Test on non-linearly-separable data to show the perceptron's limitations
- Compare against `sklearn.linear_model.Perceptron`

## License

This project is licensed under the MIT License.
