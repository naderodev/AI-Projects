import pandas as pd
def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    # remplacer les valeurs 0 impossibles par NaN
    cols = ["Glucose", "BloodPressure", "BMI"]
    for col in cols:
        df[col] = df[col].replace(0, df[col].median())
    return df