import pandas as pd
import seaborn as sns
import os

def download_iris_data():
    """Seaborn'dan iris veri setini indir"""
    
    os.makedirs('data/raw', exist_ok=True)
    
    df = sns.load_dataset('iris')
    
    df.to_csv('data/raw/iris.csv', index=False)
    
    print("✅ Veri seti indirildi: data/raw/iris.csv")
    print(f"Veri boyutu: {df.shape}")
    print(f"Kolonlar: {list(df.columns)}")
    print(f"Eksik değerler:\n{df.isnull().sum()}")
    print(f"Örnek veri:\n{df.head()}")
    
    return df

if __name__ == "__main__":
    download_iris_data()