from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


def K_means_evaluate(x,y_true):
    num_clusters = int(y_true.max().item()) + 1  # Define the number of clusters
    kmeans = KMeans(n_clusters=num_clusters, random_state = 42)#,init = 'k-means++'
    cluster_labels = kmeans.fit_predict(x.detach().numpy(),y=y_true)

    nmi = normalized_mutual_info_score(y_true.cpu().numpy(), cluster_labels)
    ari = adjusted_rand_score(y_true.cpu().numpy(), cluster_labels)
    print(f"nmi:{nmi}ari:{ari}")