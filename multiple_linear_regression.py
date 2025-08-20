import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional

class MultipleLinearRegression:
    def __init__(self):
        self.coefficients = None
        self.intercept = None
        self.r_squared = None
        self.mse = None
        self.fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        n_samples, n_features = X.shape
        
        X_with_intercept = np.column_stack([np.ones(n_samples), X])
        
        theta = np.linalg.inv(X_with_intercept.T @ X_with_intercept) @ X_with_intercept.T @ y
        
        self.intercept = theta[0]
        self.coefficients = theta[1:]
        self.fitted = True
        
        y_pred = self.predict(X)
        self.mse = np.mean((y - y_pred) ** 2)
        
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        self.r_squared = 1 - (ss_res / ss_tot)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        return self.intercept + X @ self.coefficients
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def get_params(self) -> dict:
        if not self.fitted:
            raise ValueError("Model must be fitted before getting parameters")
        
        return {
            'intercept': self.intercept,
            'coefficients': self.coefficients,
            'r_squared': self.r_squared,
            'mse': self.mse
        }
    
    def plot_residuals(self, X: np.ndarray, y: np.ndarray) -> None:
        if not self.fitted:
            raise ValueError("Model must be fitted before plotting residuals")
        
        y_pred = self.predict(X)
        residuals = y - y_pred
        
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_pred, residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted Values')
        
        plt.subplot(1, 2, 2)
        plt.scatter(y, y_pred, alpha=0.7)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted Values')
        
        plt.tight_layout()
        plt.show()

def generate_sample_data(n_samples: int = 100, n_features: int = 3, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if random_state is not None:
        np.random.seed(random_state)
    
    X = np.random.randn(n_samples, n_features)
    
    true_coefficients = np.random.randn(n_features) * 2
    true_intercept = np.random.randn() * 5
    
    y = true_intercept + X @ true_coefficients + np.random.randn(n_samples) * noise
    
    return X, y, true_coefficients, true_intercept

def main():
    print("Multiple Linear Regression Implementation")
    print("=" * 50)
    
    X, y, true_coef, true_intercept = generate_sample_data(n_samples=200, n_features=3, noise=0.5, random_state=42)
    
    print(f"Generated dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"True coefficients: {true_coef}")
    print(f"True intercept: {true_intercept:.3f}")
    print()
    
    model = MultipleLinearRegression()
    model.fit(X, y)
    
    params = model.get_params()
    print("Model Results:")
    print(f"Estimated intercept: {params['intercept']:.3f}")
    print(f"Estimated coefficients: {params['coefficients']}")
    print(f"R-squared: {params['r_squared']:.4f}")
    print(f"Mean Squared Error: {params['mse']:.4f}")
    print()
    
    X_test, y_test, _, _ = generate_sample_data(n_samples=50, n_features=3, noise=0.5, random_state=123)
    test_score = model.score(X_test, y_test)
    print(f"Test R-squared: {test_score:.4f}")
    
    y_pred = model.predict(X_test[:5])
    print("\nSample predictions vs actual values:")
    for i in range(5):
        print(f"Predicted: {y_pred[i]:.3f}, Actual: {y_test[i]:.3f}")
    
    try:
        model.plot_residuals(X, y)
    except:
        print("\nNote: Plotting requires matplotlib display capability")

if __name__ == "__main__":
    main()