"""
Separation Index (SI) computation and SI-based observation ranking.

Implementation of the Separation Index as described in:
"Boosting Bitcoin Minute Trend Prediction Using the Separation Index"
(Shahsafdari & Kalhor, 2024, arXiv:2406.17083v2)

The Separation Index measures the degree of separability between data points
from distinct classes by computing the fraction of data points whose nearest
neighbor shares the same class label. It is equivalent to the accuracy of a
1-nearest-neighbor classifier.

SI(Data) = (1/m) * sum_{i=1}^{m} delta(l_i, l_{i*})

where:
    i* = argmin_{q != i} ||x_i - x_q||_2   (nearest neighbor of x_i)
    delta(l_i, l_{i*}) = 1 if l_i == l_{i*}, else 0  (Kronecker delta)
"""

import numpy as np


def normalize_minmax(X):
    """
    Min-Max normalize each feature dimension to [0, 1].

    As stated in the paper: "the input data is normalized at each dimension."

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Data matrix.

    Returns
    -------
    X_norm : np.ndarray of shape (m, n)
        Normalized data matrix with values in [0, 1].
    """
    X = np.array(X, dtype=np.float64)
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    ranges = maxs - mins
    # Avoid division by zero for constant features
    ranges[ranges == 0] = 1.0
    return (X - mins) / ranges


def compute_distance_matrix(X):
    """
    Compute squared Euclidean distance matrix using the efficient method
    from Section 2.1, Eq. 4:

        M = X @ X^T                      (correlation matrix)
        d = diag(M)                      (diagonal of M)
        W = [d, d, ..., d]              (d repeated as columns)
        D = W + W^T - 2*M               (squared distance matrix)

    This leverages the identity:
        ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 * x_i . x_j

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Data matrix with m samples and n features.

    Returns
    -------
    D : np.ndarray of shape (m, m)
        Squared Euclidean distance matrix where D[i,j] = ||x_i - x_j||^2.
    """
    X = np.array(X, dtype=np.float64)
    M = X @ X.T
    d = np.diag(M)
    m = X.shape[0]
    W = np.tile(d.reshape(-1, 1), (1, m))
    D = W + W.T - 2 * M
    # Clamp small negative values from floating point errors
    D = np.maximum(D, 0.0)
    return D


def separation_index(X, labels, normalize=True):
    """
    Compute the Separation Index (SI) as defined in Section 2.1, Eq. 1.

    SI(Data) = (1/m) * sum_{i=1}^{m} delta(l_i, l_{i*})

    SI is a normalized value in [0, 1]:
        - 0 indicates minimal separation (nearest neighbors mostly differ in class)
        - 1 indicates maximum separation (all nearest neighbors share class label)

    This value equals the accuracy achievable by a 1-nearest-neighbor classifier.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Data matrix with m samples and n features.
    labels : np.ndarray of shape (m,)
        Class labels for each data point.
    normalize : bool, optional
        Whether to apply min-max normalization (default True, as per paper).

    Returns
    -------
    si : float
        Separation Index value in [0, 1].
    """
    X = np.array(X, dtype=np.float64)
    labels = np.array(labels)

    if normalize:
        X = normalize_minmax(X)

    m = X.shape[0]
    D = compute_distance_matrix(X)

    # Set diagonal to infinity so a point is not its own nearest neighbor
    np.fill_diagonal(D, np.inf)

    # Find the nearest neighbor index for each point (Eq. 1: i* = argmin)
    nearest_neighbors = np.argmin(D, axis=1)

    # Kronecker delta: 1 if labels match, 0 otherwise (Eq. 2)
    same_label = (labels[nearest_neighbors] == labels).astype(np.float64)

    si = np.sum(same_label) / m
    return si


def si_ranking(observation_sets, labels, normalize=True):
    """
    Algorithm 1: SI ranking for observation selection.

    Greedy algorithm that iteratively selects the observation set (feature group)
    that maximizes the Separation Index when combined with previously selected sets.

    The process continues until all observation sets have been ranked. The resulting
    SI curve (Figure 1 in the paper) shows an expected increasing trend where:
    - Early additions yield significant SI improvements
    - Later additions plateau or may even decrease SI
    - The optimal subset is where SI stops meaningfully increasing

    Parameters
    ----------
    observation_sets : list of np.ndarray
        Each element is an array of shape (m, n_i) representing one observation
        set (feature group). All must have the same number of samples m.
    labels : np.ndarray of shape (m,)
        Class labels for each data point.
    normalize : bool, optional
        Whether to normalize when computing SI.

    Returns
    -------
    selected_order : list of int
        Indices of observation sets in the order they were selected.
    si_values : list of float
        SI value after adding each observation set in the selected order.
    """
    labels = np.array(labels)
    N = len(observation_sets)
    remaining = set(range(N))
    selected = []
    si_values = []

    while remaining:
        best_si = -1.0
        best_idx = None

        for idx in remaining:
            # Combine already-selected sets with candidate
            candidate_features = [
                np.array(observation_sets[i], dtype=np.float64)
                for i in selected
            ]
            candidate_features.append(
                np.array(observation_sets[idx], dtype=np.float64)
            )
            combined = np.hstack(candidate_features)

            si = separation_index(combined, labels, normalize=normalize)

            if si > best_si:
                best_si = si
                best_idx = idx

        selected.append(best_idx)
        remaining.remove(best_idx)
        si_values.append(best_si)

    return selected, si_values
