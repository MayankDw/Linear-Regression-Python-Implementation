# Simple Multiple Linear Regression - Easy to Understand

## What This Program Does

This is a **beginner-friendly** implementation of multiple linear regression that predicts a number based on multiple input features. Think of it like this:

- **Input**: Several numbers (features) like house size, number of bedrooms
- **Output**: One number (prediction) like house price
- **Goal**: Find the best formula to connect inputs to outputs

## How It Works (Simple Explanation)

### The Math Behind It
Linear regression finds the best straight line (or plane) that fits through your data points. The formula is:

```
Prediction = Intercept + (Coefficient1 × Feature1) + (Coefficient2 × Feature2) + ...
```

**Example**: House Price = 3,558 + (103 × Size) + (2,781 × Bedrooms)

### What the Program Does
1. **Takes your data** (features and targets)
2. **Finds the best coefficients** using math (Normal Equation)
3. **Makes predictions** for new data
4. **Tells you how good** the predictions are (R-squared score)

## Key Parts of the Code

### SimpleLinearRegression Class
- `train(X, y)`: Learns the best coefficients from your data
- `predict(X)`: Makes predictions for new data
- `evaluate(X, y)`: Shows how accurate the model is

### What Each Method Does

#### 1. Training (`train` method)
```python
# What happens inside:
# 1. Add column of 1s to data (for intercept)
# 2. Use math formula: theta = (X^T × X)^(-1) × X^T × y
# 3. Extract intercept and coefficients
# 4. Store them for making predictions
```

#### 2. Predicting (`predict` method)
```python
# What happens inside:
# prediction = intercept + (coef1 × feature1) + (coef2 × feature2) + ...
```

#### 3. Evaluating (`evaluate` method)
```python
# R-squared score:
# 1.0 = Perfect predictions
# 0.5 = Decent predictions  
# 0.0 = Bad predictions (no better than guessing the average)
```

## Example Usage

```python
# Step 1: Create the model
model = SimpleLinearRegression()

# Step 2: Prepare your data
X = [[1000, 2], [1500, 3], [2000, 4]]  # [size, bedrooms]
y = [100000, 150000, 200000]           # prices

# Step 3: Train the model
model.train(X, y)

# Step 4: Make predictions
new_house = [[1800, 3]]  # 1800 sqft, 3 bedrooms
price = model.predict(new_house)
print(f"Predicted price: ${price[0]:,.0f}")
```

## Sample Datasets Included

### 1. House Price Prediction
- **Features**: House size (sqft), Number of bedrooms
- **Target**: House price ($)
- **Use case**: Real estate price estimation

### 2. Student Exam Scores
- **Features**: Hours studied, Previous grade
- **Target**: Exam score (0-100)
- **Use case**: Academic performance prediction

### 3. Simple Linear Relationship
- **Features**: Single number (x)
- **Target**: Another number (y)
- **Use case**: Understanding basic linear relationships

## Understanding the Output

When you run the program, you'll see:

```
Model trained successfully!
Intercept: 3557.600
Coefficients: [103.04 2780.69]
R-squared: 0.9981
```

**What this means**:
- **Intercept**: Base value when all features are zero
- **Coefficients**: How much each feature affects the prediction
- **R-squared**: How well the model fits (higher = better, max = 1.0)

## Why This Implementation is Simple

1. **Clear variable names**: `intercept`, `coefficients`, `is_trained`
2. **Lots of comments**: Every step explained in plain English
3. **Simple examples**: Real-world scenarios you can understand
4. **Step-by-step**: Each operation broken down
5. **No complex features**: Just the core algorithm

## Requirements

- Python 3.6+
- NumPy (for mathematical operations)

## Running the Code

```bash
python3 simple_linear_regression.py
```

This will run all three examples and show you how the algorithm works with different types of data.

## When to Use Linear Regression

✅ **Good for**:
- Predicting continuous numbers (prices, scores, temperatures)
- Understanding which features matter most
- Simple, interpretable models

❌ **Not good for**:
- Complex non-linear relationships
- Classification problems (yes/no, categories)
- When you have very few data points