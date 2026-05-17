import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
'''
    This code is provided by ChatGPT
'''

class MiniSOM:
    """
    Minimal Self-Organizing Map (SOM).
    - input: pandas.DataFrame or 2D numpy array (samples x features)
    - grid: (n_rows, n_cols) size of the 2D map
    - learning_rate: initial learning rate
    - sigma: initial neighborhood radius (usually max(n_rows, n_cols)/2)
    - n_iter: number of iterations (epochs)
    """

    def __init__(self, grid=(10,10), learning_rate=0.5, sigma=None, n_iter=1000, random_seed=None):
        self.grid = tuple(grid)
        self.learning_rate = float(learning_rate)
        self.sigma = sigma
        self.n_iter = int(n_iter)
        self.random_seed = random_seed
        self._fitted = False

    def _validate_and_prepare(self, X):
        # Accept pandas DataFrame or numpy array
        if isinstance(X, pd.DataFrame):
            X = X.values.astype(float)
        else:
            X = np.asarray(X, dtype=float)
            if X.ndim != 2:
                raise ValueError("Input must be 2D (samples x features).")
        # normalize (z-score) per feature to avoid scale issues
        mean = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)
        std[std == 0] = 1.0
        Xn = (X - mean) / std
        return Xn, mean, std

    def _init_weights(self, n_features):
        rng = np.random.default_rng(self.random_seed)
        n_nodes = self.grid[0] * self.grid[1]
        # initialize small random weights ~ N(0,1)
        self.weights = rng.standard_normal((n_nodes, n_features))
        # precompute node coordinates for distance calculations
        rows = np.repeat(np.arange(self.grid[0]), self.grid[1])
        cols = np.tile(np.arange(self.grid[1]), self.grid[0])
        self._coords = np.stack([rows, cols], axis=1)  # shape (n_nodes, 2)
        # default sigma
        if self.sigma is None:
            self.sigma = max(self.grid) / 2.0

    def _bmu_index(self, x):
        # returns index of best matching unit (node) for sample x
        dists = np.linalg.norm(self.weights - x, axis=1)
        return np.argmin(dists)

    def _neighborhood_func(self, dist_sq, sigma):
        # Gaussian neighborhood (un-normalized)
        return np.exp(-dist_sq / (2 * (sigma ** 2)))

    def fit(self, X):
        """
        Fit the SOM to data X (pandas.DataFrame or numpy array).
        Training uses n_iter iterations where, each iteration, a single data
        vector is chosen (randomly) and weights are updated (online training).
        """
        Xn, mean, std = self._validate_and_prepare(X)
        self._mean = mean
        self._std = std
        n_samples, n_features = Xn.shape
        self._init_weights(n_features)
        n_nodes = self.weights.shape[0]

        # time/constants for decay
        tau = self.n_iter / np.log(self.sigma) if self.sigma > 0 else float(self.n_iter)
        lr0 = self.learning_rate
        sigma0 = self.sigma

        rng = np.random.default_rng(self.random_seed)

        for t in range(self.n_iter):
            # pick a random sample (online)
            x = Xn[rng.integers(0, n_samples)]

            # decaying learning rate and sigma
            lr_t = lr0 * np.exp(-t / self.n_iter)
            sigma_t = sigma0 * np.exp(-t / tau)

            # find BMU
            bmu_idx = self._bmu_index(x)
            bmu_coord = self._coords[bmu_idx]  # (r, c)

            # compute squared grid distances from BMU to all nodes
            diff = self._coords - bmu_coord  # shape (n_nodes, 2)
            dist_sq = np.sum(diff ** 2, axis=1)

            # neighborhood influence
            h = self._neighborhood_func(dist_sq, sigma_t)  # shape (n_nodes,)

            # update weights: w <- w + lr_t * h[:,None] * (x - w)
            delta = lr_t * h[:, None] * (x - self.weights)
            self.weights += delta

        self._fitted = True
        return self

    def predict(self, X):
        """
        Return BMU index (flattened index between 0 and n_nodes-1) for each input sample.
        Accepts pandas DataFrame or numpy array.
        """
        if not self._fitted:
            raise RuntimeError("MiniSOM must be fitted before calling predict().")
        Xn, _, _ = self._validate_and_prepare(X)
        # Note: _validate_and_prepare returns standardized data based on sample stats
        # but weights were trained on standardized data computed with original fit data.
        # To avoid mismatch, we standardize using the training mean/std stored in fit.
        Xn = (np.asarray(X, dtype=float) - self._mean) / self._std

        # compute distances to all nodes efficiently
        # (samples x nodes) using broadcasting
        # but keep memory reasonable by looping if very large
        n_samples = Xn.shape[0]
        n_nodes = self.weights.shape[0]
        result = np.empty(n_samples, dtype=int)
        for i in range(n_samples):
            result[i] = np.argmin(np.linalg.norm(self.weights - Xn[i], axis=1))
        return result

    def transform(self, X):
        """
        Map each sample to BMU coordinates (row, col).
        Returns array shape (n_samples, 2)
        """
        bmu_idxs = self.predict(X)
        return self._coords[bmu_idxs]

    def get_weights(self):
        """Return weights reshaped to (n_rows, n_cols, n_features)."""
        if not self._fitted:
            raise RuntimeError("MiniSOM must be fitted before calling get_weights().")
        return self.weights.reshape((self.grid[0], self.grid[1], -1))

    def winner_grid_map(self, X):
        """
        Return a dictionary mapping BMU coords (r,c) -> list of sample indices that map to that node.
        Useful for visualization (e.g., plotting counts on the grid).
        """
        bmu_idxs = self.predict(X)
        mapping = {}
        for sample_idx, node_idx in enumerate(bmu_idxs):
            coord = tuple(self._coords[node_idx])
            mapping.setdefault(coord, []).append(sample_idx)
        return mapping

def plot_u_matrix(som, ax=None, cmap="viridis"):
    """
    Plot the U-Matrix of a trained MiniSOM.
    
    - som: a fitted MiniSOM instance
    - ax: optional matplotlib Axes
    - cmap: colormap (default viridis)
    """
    if not som._fitted:
        raise RuntimeError("SOM must be fitted before plotting U-Matrix.")

    weights = som.get_weights()  # shape (rows, cols, features)
    n_rows, n_cols, n_features = weights.shape

    u_matrix = np.zeros((n_rows, n_cols))

    # for each neuron, compute mean distance to neighbors
    for r in range(n_rows):
        for c in range(n_cols):
            neighbors = []
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:  # 4-neighborhood
                rr, cc = r+dr, c+dc
                if 0 <= rr < n_rows and 0 <= cc < n_cols:
                    neighbors.append(weights[rr, cc])
            if neighbors:
                dist = cdist([weights[r, c]], neighbors).mean()
                u_matrix[r, c] = dist

    if ax is None:
        fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(u_matrix, cmap=cmap, origin="upper")
    ax.set_title("SOM U-Matrix")
    plt.colorbar(im, ax=ax, shrink=0.7)
    return ax

def plot_umatrix_with_labels(som, df, labels, ax=None, cmap="viridis", max_labels=3):
    """
    Plot U-Matrix with data labels overlaid on their BMU positions.
    
    som     : fitted MiniSOM
    df      : pandas DataFrame of input data (same shape as used for training)
    labels  : sequence of labels (len(labels) == len(df))
    ax      : optional matplotlib Axes
    cmap    : colormap for U-Matrix
    max_labels : max number of distinct labels shown per cell (to avoid clutter)
    """
    if not som._fitted:
        raise RuntimeError("SOM must be fitted before plotting.")

    coords = som.transform(df)
    n_rows, n_cols, _ = som.get_weights().shape

    # draw base U-Matrix
    ax = plot_u_matrix(som, ax=ax, cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])

    # group labels by their BMU coordinate
    label_map = {}
    for (r, c), label in zip(coords, labels):
        label_map.setdefault((r, c), []).append(str(label))

    # annotate cells
    for (r, c), lbls in label_map.items():
        unique = pd.Series(lbls).value_counts().index[:max_labels]
        text = "\n".join(unique)
        ax.text(c, r, text, ha="center", va="center", color="white",
                fontsize=8, fontweight="bold", path_effects=None)

    ax.set_title("SOM U-Matrix with Labels")
    return ax

