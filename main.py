import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings

warnings.filterwarnings('ignore')

class HousePricePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data(self, filepath):
        data = pd.read_csv(filepath)
        return data
    
    def preprocess_data(self, data):
        data = data.dropna()
        X = data.drop('price', axis=1)
        y = data['price']
        self.feature_columns = X.columns
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled, y
    
    def train_model(self, X, y, model_type='rf'):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        if model_type == 'linear':
            self.model = LinearRegression()
        else:
            self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print("=" * 50)
        print("Model Performance Metrics")
        print("=" * 50)
        print(f"Mean Absolute Error: ${mae:,.2f}")
        print(f"Root Mean Squared Error: ${rmse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        print("=" * 50)

def main():
    predictor = HousePricePredictor()
    try:
        data = predictor.load_data('data/house_prices.csv')
        X, y = predictor.preprocess_data(data)
        predictor.train_model(X, y, model_type='rf')
        predictor.save_model('models/house_price_model.pkl')
        print("\nTraining complete!")
    except FileNotFoundError:
        print("Error: Ensure data/house_prices.csv exists")

if __name__ == "__main__":
    main()