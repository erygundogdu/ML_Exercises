import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    # Your code here
    X = data.copy()
    X_n = (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0,keepdims=True)
    cov = (X_n.T @ X_n) / (X.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    pc = eigenvectors[:,::-1]
    pc = pc[:,:k]
    msk = np.ones(k)
    for i, v in enumerate(pc.T):
        first = v[np.abs(v) > 1e-10][0]
        if first < 0:
            msk[i] = -1
    return  np.round(msk * pc,4)
