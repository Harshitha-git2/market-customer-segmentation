from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def find_optimal_clusters(data):

    inertia = []

    for i in range(1, 11):

        kmeans = KMeans(
            n_clusters=i,
            init='k-means++',
            random_state=42
        )

        kmeans.fit(data)

        inertia.append(kmeans.inertia_)

    plt.figure(figsize=(8,5))

    plt.plot(range(1,11), inertia, marker='o')

    plt.title('Elbow Method')

    plt.xlabel('Clusters')

    plt.ylabel('WCSS')

    plt.savefig('outputs/elbow_method.png')

def perform_clustering(data, n_clusters=5):

    kmeans = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        random_state=42
    )

    clusters = kmeans.fit_predict(data)

    return clusters