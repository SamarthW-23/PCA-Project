from sklearn.preprocessing import StandardScaler


def standardize_features(X):
    """
    Standardize feature matrix X using z-score scaling.

    Parameters:
        X : pandas DataFrame or numpy array

    Returns:
        X_scaled : standardized feature matrix
        scaler   : fitted StandardScaler object
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler