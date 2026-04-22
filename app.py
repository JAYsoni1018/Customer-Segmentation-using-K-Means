import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Load Dataset
# ---------------------------
data = pd.read_csv("Mall_Customers.csv")

# Select features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add clusters to dataset
data['Cluster'] = clusters

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Customer Segmentation using K-Means")

st.sidebar.header("Enter Customer Details")

income = st.sidebar.slider("Annual Income (k$)", 10, 150, 50)
score = st.sidebar.slider("Spending Score (1-100)", 1, 100, 50)

# Predict cluster
user_input = np.array([[income, score]])
user_scaled = scaler.transform(user_input)
user_cluster = kmeans.predict(user_scaled)[0]

# ---------------------------
# Cluster Descriptions
# ---------------------------
cluster_info = {
    0: "Medium Income, Medium Spending — Average Customers", # red
    1: "High Income, High Spending — Premium Customers",   # blue
    2: "Low Income, High Spending — Target Customers",     # green
    3: "High Income, Low Spending — Careful Customers",    # purple
    4: "Low Income, Low Spending — Low Value Customers",   # orange
}

# ---------------------------
# Plot
# ---------------------------
fig, ax = plt.subplots()

colors = ['red', 'blue', 'green', 'purple', 'orange']

for i in range(5):
    ax.scatter(
        X[clusters == i]['Annual Income (k$)'],
        X[clusters == i]['Spending Score (1-100)'],
        c=colors[i],
        label=f'Cluster {i}'
    )

# Plot user point
ax.scatter(income, score, c='black', s=200, label='User Input')

ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")
ax.set_title("Customer Segmentation")
ax.legend()

st.pyplot(fig)

# ---------------------------
# Output Text
# ---------------------------
st.subheader("Prediction Result")

st.success(f"You belong to: Cluster {user_cluster}")

st.info(cluster_info[user_cluster])

# Show all clusters
st.subheader("Cluster Categories")

for i, text in cluster_info.items():
    st.write(f"Cluster {i}: {text}")