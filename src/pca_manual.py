import numpy as np


def manual_pca(X_scaled, n_components=2):
    """
    Perform PCA manually using covariance matrix and eigen decomposition.

    Parameters:
        X_scaled : standardized data matrix
        n_components : number of principal components to keep

    Returns:
        X_pca : transformed data
        eigenvalues : sorted eigenvalues
        eigenvectors : sorted eigenvectors
        explained_variance_ratio : variance ratio of each component
    """
    cov_matrix = np.cov(X_scaled, rowvar=False)     # np.cov function computes the covariance matrix for the features. As here we have 30 features, our cov_matrix will be a 30x30 square matrix.
                                                    # Our dataset is in the form of row-> sample and coloumn->feature. Hence rowvar is set to False, as our variables here are in the coloumn and not row.

    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix) #This function returns the value of eigen values in ascending order and their corresponding normalized eigen vectors for the covariance matrix

    sorted_idx = np.argsort(eigenvalues)[::-1] #sorts the eigen values
    eigenvalues = eigenvalues[sorted_idx] 
    eigenvectors = eigenvectors[:, sorted_idx] #sorts the eigen vectors

    principal_components = eigenvectors[:, :n_components] #First 'n' eigen vectors (principal components) obtained
    X_pca = X_scaled @ principal_components #This step takes our original scaled data and expresses it in new coordinate system given by PCs

    explained_variance_ratio = eigenvalues / np.sum(eigenvalues) #Computes the variance ration for each of the PCs (here 30 PCs)

    return X_pca, eigenvalues, eigenvectors, explained_variance_ratio