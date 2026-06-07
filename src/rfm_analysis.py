def generate_cluster_report(df):

    report = df.groupby('Cluster').mean(numeric_only=True)

    return report