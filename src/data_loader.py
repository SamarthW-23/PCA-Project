import numpy as np
from sklearn.datasets import load_breast_cancer

def load_data():
    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y= dataset.target
    feature_names = dataset.feature_names
    target_names = dataset.target_names

    return X, y, feature_names, target_names