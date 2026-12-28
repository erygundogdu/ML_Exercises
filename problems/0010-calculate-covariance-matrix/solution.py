def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    # Your code here
    import numpy as np
    vectors_np = np.array(vectors)
    mean = vectors_np.mean(axis=1,keepdims=True)
    vectors_np = vectors_np - mean

    cov = (vectors_np @ vectors_np.T) / (len(vectors[0])-1)

    

    return cov.tolist()