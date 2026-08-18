import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

def generate_student_dataset(n_samples=200, seed=42):
    """
    Synthesizes realistic academic dataset for 200 students.
    """
    np.random.seed(seed)
    
    hours_studied = np.clip(np.random.normal(25, 9, n_samples), 2, 55).round(1)
    sleep_hours = np.clip(np.random.normal(7.2, 1.2, n_samples), 4.0, 10.0).round(1)
    extracurricular_hours = np.clip(np.random.normal(6, 3.5, n_samples), 0, 18).round(1)
    previous_score = np.clip(np.random.normal(76, 11, n_samples), 45, 98).round(1)
    attendance_rate = np.clip(np.random.normal(87, 9, n_samples), 55, 100).round(1)
    tutoring_sessions = np.random.randint(0, 8, n_samples)
    stress_level = np.random.randint(1, 11, n_samples)
    
    # Calculate synthetic target performance score with noise
    target = (
        0.42 * previous_score +
        0.32 * (hours_studied / 50.0 * 100.0) +
        0.16 * attendance_rate +
        1.10 * tutoring_sessions
    )
    
    # Sleep effect
    sleep_effect = np.where((sleep_hours >= 7.0) & (sleep_hours <= 8.5), 3.5, 
                   np.where(sleep_hours < 6.0, - (6.0 - sleep_hours) * 2.8, - (sleep_hours - 8.5) * 1.2))
    
    # Stress effect
    stress_effect = np.where(stress_level > 6, - (stress_level - 6) * 1.4, 0.5)
    
    # Random realistic noise
    noise = np.random.normal(0, 2.2, n_samples)
    
    performance_score = np.clip(target + sleep_effect + stress_effect + noise, 40, 100).round(1)
    
    df = pd.DataFrame({
        'Hours Studied': hours_studied,
        'Sleep Hours': sleep_hours,
        'Extracurricular Hours': extracurricular_hours,
        'Previous Score (%)': previous_score,
        'Attendance Rate (%)': attendance_rate,
        'Tutoring Sessions': tutoring_sessions,
        'Stress Level (1-10)': stress_level,
        'Performance Score': performance_score
    })
    
    return df

def train_model(df):
    """
    Trains a Random Forest Regressor on the dataset.
    """
    feature_cols = [
        'Hours Studied', 'Sleep Hours', 'Extracurricular Hours',
        'Previous Score (%)', 'Attendance Rate (%)', 'Tutoring Sessions',
        'Stress Level (1-10)'
    ]
    
    X = df[feature_cols]
    y = df['Performance Score']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    
    return model, r2, mae, importances, feature_cols
