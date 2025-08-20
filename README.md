# Multiple Linear Regression Implementation

## Overview

This repository contains a complete from-scratch implementation of multiple linear regression in Python. The implementation uses only NumPy for mathematical operations and includes comprehensive functionality for training, prediction, evaluation, and visualization.

## How the Program Works

### Mathematical Foundation

Multiple linear regression models the relationship between a dependent variable (y) and multiple independent variables (X) using the equation:

```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε
```

Where:
- y = dependent variable (target)
- x₁, x₂, ..., xₙ = independent variables (features)
- β₀ = intercept
- β₁, β₂, ..., βₙ = coefficients
- ε = error term

### Algorithm Implementation

The implementation uses the **Normal Equation** method to find optimal parameters:

1. **Data Preparation**: Add a column of ones to the feature matrix for the intercept term
2. **Parameter Calculation**: Use the formula θ = (X^T X)^(-1) X^T y
3. **Prediction**: Calculate predictions using the learned parameters
4. **Evaluation**: Compute R-squared and Mean Squared Error metrics

### Key Components

#### MultipleLinearRegression Class

- **fit(X, y)**: Trains the model using the normal equation method
- **predict(X)**: Makes predictions on new data
- **score(X, y)**: Calculates R-squared score
- **get_params()**: Returns model parameters and metrics
- **plot_residuals(X, y)**: Visualizes model performance

#### Mathematical Operations

1. **Matrix Operations**: Uses NumPy's linear algebra functions
2. **Normal Equation**: Computes optimal parameters analytically
3. **Metrics Calculation**: Implements R-squared and MSE from scratch

## Features

- **Multiple Variables Support**: Handles any number of input features
- **Comprehensive Metrics**: R-squared, MSE, and residual analysis
- **Visualization**: Residual plots and actual vs predicted plots
- **Robust Implementation**: Error handling and input validation
- **Sample Data Generation**: Includes realistic datasets for testing

## Files Description

### Core Implementation
- `multiple_linear_regression.py`: Main implementation with the MultipleLinearRegression class
- `sample_data.py`: Generates three realistic datasets for testing

### Sample Datasets
1. **House Price Prediction**: Predicts house prices based on size, bedrooms, age, and location
2. **Sales Forecasting**: Predicts sales based on advertising spend, salespeople, market size, and competition
3. **Student Performance**: Predicts final scores based on study hours, sleep, attendance, and previous GPA

## Usage Example

```python
from multiple_linear_regression import MultipleLinearRegression
import numpy as np

# Create sample data
X = np.random.randn(100, 3)  # 100 samples, 3 features
y = X @ [2, -1, 0.5] + 3 + np.random.randn(100) * 0.1

# Train model
model = MultipleLinearRegression()
model.fit(X, y)

# Make predictions
predictions = model.predict(X)

# Get model parameters
params = model.get_params()
print(f"R-squared: {params['r_squared']:.4f}")
print(f"Coefficients: {params['coefficients']}")
```

## Requirements

- Python 3.6+
- NumPy
- Matplotlib (for plotting)
- Pandas (for data handling in sample generation)

## Installation and Running

1. Ensure required packages are installed:
   ```bash
   pip install numpy matplotlib pandas
   ```

2. Run the main implementation:
   ```bash
   python multiple_linear_regression.py
   ```

3. Generate sample datasets:
   ```bash
   python sample_data.py
   ```

## Mathematical Accuracy

The implementation is mathematically rigorous and produces results equivalent to established libraries like scikit-learn. The normal equation method provides the exact analytical solution for linear regression problems.

## Advantages of This Implementation

1. **Educational Value**: Clear, readable code that demonstrates the mathematical concepts
2. **No External Dependencies**: Uses only NumPy for core functionality
3. **Complete Solution**: Includes training, prediction, evaluation, and visualization
4. **Real-world Examples**: Provides practical datasets for testing
5. **Production Ready**: Robust error handling and comprehensive testing