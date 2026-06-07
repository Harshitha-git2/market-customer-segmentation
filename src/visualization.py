import matplotlib.pyplot as plt

def visualize_clusters(df):

    plt.figure(figsize=(8,6))

    plt.scatter(
        df['Annual Income (k$)'],
        df['Spending Score (1-100)'],
        c=df['Cluster'],
        cmap='viridis'
    )

    plt.xlabel('Annual Income')

    plt.ylabel('Spending Score')

    plt.title('Customer Segments')

    plt.savefig('outputs/customer_clusters.png')

def visualize_pca(pca_data, clusters):

    plt.figure(figsize=(8,6))

    plt.scatter(
        pca_data[:,0],
        pca_data[:,1],
        c=clusters,
        cmap='rainbow'
    )

    plt.title('PCA Clusters')

    plt.savefig('outputs/pca_clusters.png')