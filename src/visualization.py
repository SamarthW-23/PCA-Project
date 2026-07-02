import matplotlib.pyplot as plt
import numpy as np


def plot_pca_scatter(X_pca, y, target_names):
    plt.figure(figsize=(8, 6))

    for label, name in enumerate(target_names):
        plt.scatter(
            X_pca[y == label, 0],
            X_pca[y == label, 1],
            label=name,
            alpha=0.7
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("PCA Projection of Breast Cancer Dataset")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_explained_variance(pca):
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    plt.figure(figsize=(8, 5))
    plt.bar(
        range(1, len(explained) + 1),
        explained,
        alpha=0.7,
        label="Individual explained variance"
    )
    plt.plot(
        range(1, len(cumulative) + 1),
        cumulative,
        marker="o",
        color="red",
        label="Cumulative explained variance"
    )

    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Explained Variance by Principal Components")
    plt.legend()
    plt.grid(True)
    plt.show()