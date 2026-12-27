import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sensor_cols=["Air temperature","Process temperature","Rotational speed","Torque","Tool wear"]

cat_cols=["Type"]
leak_cols=["TWF","HDF","PWF","OSF","RNF"]
target="Machine failure"

def load_data(path):
    return pd.read_csv(path)

def split_data(df, test_size=0.2, random_state=42):
    X=df[cat_cols+sensor_cols]
    y=df[target]
    return train_test_split(X,y,test_size=test_size,stratify=y,random_state=random_state)

def build_processor():
    return ColumnTransformer([
        ("num" , StandardScaler(),sensor_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"),cat_cols),
    ])