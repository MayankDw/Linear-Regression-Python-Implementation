import numpy as np
import pandas as pd

def generate_house_price_data():
    np.random.seed(42)
    n_samples = 1000
    
    size = np.random.normal(2000, 500, n_samples)
    size = np.clip(size, 500, 5000)
    
    bedrooms = np.random.randint(1, 6, n_samples)
    
    age = np.random.exponential(10, n_samples)
    age = np.clip(age, 0, 50)
    
    location_score = np.random.uniform(1, 10, n_samples)
    
    price = (
        size * 150 +
        bedrooms * 5000 +
        location_score * 8000 -
        age * 1000 +
        np.random.normal(0, 15000, n_samples)
    )
    
    price = np.clip(price, 50000, 1000000)
    
    data = pd.DataFrame({
        'size_sqft': size,
        'bedrooms': bedrooms,
        'age_years': age,
        'location_score': location_score,
        'price': price
    })
    
    return data

def generate_sales_data():
    np.random.seed(123)
    n_samples = 500
    
    advertising_spend = np.random.uniform(1000, 50000, n_samples)
    num_salespeople = np.random.randint(1, 20, n_samples)
    market_size = np.random.uniform(10000, 100000, n_samples)
    competitor_count = np.random.randint(1, 10, n_samples)
    
    sales = (
        advertising_spend * 0.8 +
        num_salespeople * 2000 +
        market_size * 0.3 -
        competitor_count * 1500 +
        np.random.normal(0, 5000, n_samples)
    )
    
    sales = np.clip(sales, 5000, 200000)
    
    data = pd.DataFrame({
        'advertising_spend': advertising_spend,
        'num_salespeople': num_salespeople,
        'market_size': market_size,
        'competitor_count': competitor_count,
        'sales': sales
    })
    
    return data

def generate_student_performance_data():
    np.random.seed(456)
    n_samples = 800
    
    study_hours = np.random.uniform(0, 10, n_samples)
    sleep_hours = np.random.uniform(4, 12, n_samples)
    attendance_rate = np.random.uniform(0.3, 1.0, n_samples)
    previous_gpa = np.random.uniform(1.0, 4.0, n_samples)
    
    final_score = (
        study_hours * 8 +
        sleep_hours * 2 +
        attendance_rate * 30 +
        previous_gpa * 15 +
        np.random.normal(0, 5, n_samples)
    )
    
    final_score = np.clip(final_score, 0, 100)
    
    data = pd.DataFrame({
        'study_hours_per_day': study_hours,
        'sleep_hours_per_night': sleep_hours,
        'attendance_rate': attendance_rate,
        'previous_gpa': previous_gpa,
        'final_score': final_score
    })
    
    return data

if __name__ == "__main__":
    print("Generating Sample Datasets for Linear Regression")
    print("=" * 50)
    
    print("\n1. House Price Prediction Dataset")
    house_data = generate_house_price_data()
    print(house_data.head())
    print(f"Dataset shape: {house_data.shape}")
    house_data.to_csv('/Users/mayankdw/Python Implementations/house_prices.csv', index=False)
    print("Saved as 'house_prices.csv'")
    
    print("\n2. Sales Prediction Dataset")
    sales_data = generate_sales_data()
    print(sales_data.head())
    print(f"Dataset shape: {sales_data.shape}")
    sales_data.to_csv('/Users/mayankdw/Python Implementations/sales_data.csv', index=False)
    print("Saved as 'sales_data.csv'")
    
    print("\n3. Student Performance Dataset")
    student_data = generate_student_performance_data()
    print(student_data.head())
    print(f"Dataset shape: {student_data.shape}")
    student_data.to_csv('/Users/mayankdw/Python Implementations/student_performance.csv', index=False)
    print("Saved as 'student_performance.csv'")