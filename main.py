from src.data_preprocessing import load_and_preprocess_data
from src.clustering import find_optimal_clusters, perform_clustering
from src.visualization import visualize_clusters, visualize_pca
from src.pca_analysis import apply_pca
from src.rfm_analysis import generate_cluster_report

def main():

    file_path = 'dataset/Mall_Customers.csv'

    df, scaled_data = load_and_preprocess_data(file_path)

    find_optimal_clusters(scaled_data)

    clusters = perform_clustering(scaled_data)

    df['Cluster'] = clusters

    pca_data = apply_pca(scaled_data)

    visualize_clusters(df)

    visualize_pca(pca_data, clusters)

    report = generate_cluster_report(df)

    report.to_csv('outputs/cluster_report.csv')

    print("Project Completed Successfully!")

if __name__ == "__main__":
    main()