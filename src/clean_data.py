import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

def clean_iris_data(input_path='data/raw/iris.csv', output_path='data/processed/iris_processed.csv'):
    df = pd.read_csv(input_path)
    
    df_clean = df.copy()
    
    features = list(df_clean.drop(columns=["species"]).columns)

    df_clean["species_encoded"] = LabelEncoder().fit_transform(df_clean["species"])
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df_clean.to_csv(output_path, index=False)
    
    print("✅ Veri temizlendi ve kaydedildi:", output_path)
    print(f"Orijinal boyut: {df.shape}")
    print(f"Temizlenmiş boyut: {df_clean.shape}")
    print(f"Eksik değerler:\n{df_clean.isnull().sum().sum()} toplam eksik değer")
    
    print(f"Model özellikleri: {features}")
    
    return df_clean, features

if __name__ == "__main__":
    clean_iris_data()