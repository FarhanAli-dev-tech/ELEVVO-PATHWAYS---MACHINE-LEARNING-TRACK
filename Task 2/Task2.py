# Task 2: Customer Segmentation
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Step 1: Load Dataset
df = pd.read_csv("Mall_Customers.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Step 2: Drop CustomerID (not useful for clustering)
df = df.drop("CustomerID", axis=1)

# Step 3: Encode Genre (Male=0, Female=1)
le = LabelEncoder()
df["Genre"] = le.fit_transform(df["Genre"])

# Step 4: Select Features for Clustering
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Step 5: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 6: Elbow Method to find optimal clusters
inertia = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K, inertia, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method - Optimal k")
plt.show()

# Step 7: Apply KMeans with chosen k (let’s assume 5)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Step 8: Visualize Clusters (using Income vs Spending Score)
plt.figure(figsize=(8,6))
plt.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"],
            c=df["Cluster"], cmap="viridis", s=50)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation")
plt.colorbar(label="Cluster")
plt.show()

# Step 9: Analyze Cluster Averages
print("\nCluster Analysis:")
print(df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean())
