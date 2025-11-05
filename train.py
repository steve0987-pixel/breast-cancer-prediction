from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import pickle
import os

def main():
    print("Loading data...")
    df = pd.read_csv('data/processed/Cleanned_CSV.csv')
    print(df.columns.tolist())

    print("Preprocessing data...")
    df = df.dropna()
    X = df[['radius_mean','texture_mean','perimeter_mean']]
    y = df['diagnosis'].map({'M': 1, 'B': 0})

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    print("Training model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)


    print("Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f" Accuracy: {acc:.2f}")
    
    print("Classification Report...")
    class_report = classification_report(y_test,y_pred)
    print(f'Classfication report: {class_report}')


    print("Saving model...")
    os.makedirs('data/models', exist_ok=True)
    with open('data/models/breast_cancer_model_v3.pkl', 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)

    print("Training complete. Model saved successfully!")

if __name__ == '__main__':
    main()
