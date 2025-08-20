import numpy as np

class SimpleLinearRegression:
    """
    A simple implementation of multiple linear regression from scratch.
    
    This class predicts a target value based on multiple input features using
    the equation: y = intercept + coef1*x1 + coef2*x2 + ... + coefN*xN
    """
    
    def __init__(self):
        # These will store our learned parameters
        self.intercept = None      # The y-intercept (bias term)
        self.coefficients = None   # The slopes for each feature
        self.is_trained = False    # Flag to track if model is trained
    
    def train(self, X, y):
        """
        Train the model to learn the best coefficients.
        
        X: input features (can be 1D or 2D array)
        y: target values (1D array)
        """
        # Convert to numpy arrays if they aren't already
        X = np.array(X)
        y = np.array(y)
        
        # If X is 1D (single feature), make it 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Get the number of samples and features
        n_samples, n_features = X.shape
        
        # Step 1: Add a column of 1s to X for the intercept term
        # This turns [x1, x2] into [1, x1, x2] for each sample
        X_with_intercept = np.column_stack([np.ones(n_samples), X])
        
        # Step 2: Use the Normal Equation to find optimal parameters
        # Formula: theta = (X^T * X)^(-1) * X^T * y
        # This gives us the best parameters that minimize squared error
        
        # Calculate X transpose times X
        XtX = X_with_intercept.T @ X_with_intercept
        
        # Calculate X transpose times y
        Xty = X_with_intercept.T @ y
        
        # Solve for parameters (intercept + coefficients)
        theta = np.linalg.inv(XtX) @ Xty
        
        # Step 3: Extract intercept and coefficients
        self.intercept = theta[0]           # First value is intercept
        self.coefficients = theta[1:]       # Rest are coefficients
        
        # Mark model as trained
        self.is_trained = True
        
        print(f"Model trained successfully!")
        print(f"Intercept: {self.intercept:.3f}")
        print(f"Coefficients: {self.coefficients}")
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        X: input features to predict on
        Returns: predicted values
        """
        # Check if model is trained
        if not self.is_trained:
            raise ValueError("Model must be trained first! Call train() method.")
        
        # Convert to numpy array
        X = np.array(X)
        
        # If X is 1D, make it 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Calculate predictions: y = intercept + sum(coef * feature)
        predictions = self.intercept + X @ self.coefficients
        
        return predictions
    
    def evaluate(self, X, y):
        """
        Evaluate model performance using R-squared score.
        
        R-squared tells us how well our model fits the data:
        - 1.0 = perfect fit
        - 0.0 = no better than predicting the mean
        - negative = worse than predicting the mean
        """
        # Get predictions
        y_pred = self.predict(X)
        
        # Convert y to numpy array
        y = np.array(y)
        
        # Calculate R-squared
        # R² = 1 - (sum of squared residuals) / (total sum of squares)
        ss_residual = np.sum((y - y_pred) ** 2)  # How much we missed by
        ss_total = np.sum((y - np.mean(y)) ** 2)  # Total variation in data
        
        r_squared = 1 - (ss_residual / ss_total)
        
        # Calculate Mean Squared Error
        mse = np.mean((y - y_pred) ** 2)
        
        print(f"R-squared: {r_squared:.4f}")
        print(f"Mean Squared Error: {mse:.4f}")
        
        return r_squared, mse


def create_sample_data():
    """Create simple sample datasets for testing."""
    
    print("Creating sample datasets...")
    print("=" * 40)
    
    # Dataset 1: Simple house price prediction
    # Features: [house_size, num_bedrooms]
    # Target: price
    
    house_sizes = [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000, 3200]
    bedrooms = [2, 2, 3, 3, 3, 4, 4, 4, 5, 5]
    
    # Create realistic prices: price = 100 * size + 5000 * bedrooms + some noise
    np.random.seed(42)  # For reproducible results
    prices = []
    for size, bed in zip(house_sizes, bedrooms):
        price = 100 * size + 5000 * bed + np.random.normal(0, 5000)
        prices.append(max(price, 50000))  # Minimum price of $50k
    
    # Combine features into a 2D array
    X_houses = np.column_stack([house_sizes, bedrooms])
    y_houses = np.array(prices)
    
    print("Dataset 1 - House Prices:")
    print("Features: [house_size, num_bedrooms]")
    print("Sample data:")
    for i in range(5):
        print(f"  Size: {house_sizes[i]:4d} sqft, Bedrooms: {bedrooms[i]}, Price: ${prices[i]:,.0f}")
    print()
    
    # Dataset 2: Student exam scores
    # Features: [hours_studied, previous_grade]
    # Target: exam_score
    
    hours_studied = [2, 4, 6, 8, 10, 1, 3, 5, 7, 9]
    previous_grades = [70, 75, 80, 85, 90, 65, 72, 78, 83, 88]
    
    # Create realistic exam scores
    exam_scores = []
    for hours, prev_grade in zip(hours_studied, previous_grades):
        score = 0.6 * prev_grade + 3 * hours + np.random.normal(0, 2)
        exam_scores.append(min(max(score, 0), 100))  # Keep between 0-100
    
    X_students = np.column_stack([hours_studied, previous_grades])
    y_students = np.array(exam_scores)
    
    print("Dataset 2 - Student Exam Scores:")
    print("Features: [hours_studied, previous_grade]")
    print("Sample data:")
    for i in range(5):
        print(f"  Hours: {hours_studied[i]:2d}, Previous Grade: {previous_grades[i]:2d}, Exam Score: {exam_scores[i]:.1f}")
    print()
    
    return X_houses, y_houses, X_students, y_students


def main():
    """Main function to demonstrate the linear regression implementation."""
    
    print("Simple Multiple Linear Regression")
    print("=" * 50)
    print()
    
    # Create sample data
    X_houses, y_houses, X_students, y_students = create_sample_data()
    
    # Example 1: House Price Prediction
    print("EXAMPLE 1: House Price Prediction")
    print("-" * 35)
    
    # Create and train model
    house_model = SimpleLinearRegression()
    house_model.train(X_houses, y_houses)
    
    # Evaluate the model
    house_model.evaluate(X_houses, y_houses)
    
    # Make a prediction for a new house
    new_house = [[2000, 3]]  # 2000 sqft, 3 bedrooms
    predicted_price = house_model.predict(new_house)
    print(f"Predicted price for 2000 sqft, 3 bedroom house: ${predicted_price[0]:,.0f}")
    print()
    
    # Example 2: Student Score Prediction
    print("EXAMPLE 2: Student Exam Score Prediction")
    print("-" * 40)
    
    # Create and train model
    student_model = SimpleLinearRegression()
    student_model.train(X_students, y_students)
    
    # Evaluate the model
    student_model.evaluate(X_students, y_students)
    
    # Make a prediction for a new student
    new_student = [[6, 85]]  # 6 hours studied, 85 previous grade
    predicted_score = student_model.predict(new_student)
    print(f"Predicted exam score for student (6 hours, 85 prev grade): {predicted_score[0]:.1f}")
    print()
    
    # Example 3: Show how to use with single feature
    print("EXAMPLE 3: Simple Single Feature Example")
    print("-" * 40)
    
    # Simple relationship: y = 2x + 1 + noise
    x_simple = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    y_simple = 2 * x_simple + 1 + np.random.normal(0, 0.5, len(x_simple))
    
    simple_model = SimpleLinearRegression()
    simple_model.train(x_simple, y_simple)
    simple_model.evaluate(x_simple, y_simple)
    
    # Predict for x = 15
    prediction = simple_model.predict([15])
    print(f"For x = 15, predicted y = {prediction[0]:.2f}")
    print(f"True relationship: y = 2x + 1, so for x=15, y should be ≈ 31")


if __name__ == "__main__":
    main()