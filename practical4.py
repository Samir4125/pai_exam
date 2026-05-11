# Practical - 04
# Clustering using K-Means & DBSCAN

# =========================================================
# A) K-MEANS CLUSTERING
# =========================================================

from sklearn.cluster import KMeans
import numpy as np

# Sample Data
X = np.array([
    [1, 2],
    [1, 4],
    [10, 2],
    [10, 4]
])

# Create KMeans Model
k = KMeans(n_clusters=2, random_state=0)

# Train Model
k.fit(X)

# Output
print("Data :\n", X)

print("\nLabels :", k.labels_)

print("\nCenters :\n", k.cluster_centers_)


# =========================================================
# B) DBSCAN CLUSTERING
# =========================================================

from sklearn.cluster import DBSCAN

# Sample Data
X = np.array([
    [1, 2],
    [2, 3],
    [10, 10],
    [11, 11]
])

# Create DBSCAN Model
d = DBSCAN(eps=2, min_samples=2)

# Train Model
d.fit(X)

# Output
print("\nData :\n", X)

print("\nLabels :", d.labels_)

print("\nClusters :", set(d.labels_))