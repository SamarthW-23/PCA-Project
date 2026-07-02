from sklearn.decomposition import PCA


def apply_pca(X_scaled, n_components=2):
    """
    Apply PCA using scikit-learn.

    Parameters:
        X_scaled : standardized feature matrix
        n_components : number of principal components to keep

    Returns:
        X_pca : transformed data in reduced dimension
        pca   : fitted PCA object
    """
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca
