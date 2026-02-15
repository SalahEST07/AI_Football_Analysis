import numpy as np
from sklearn.cluster import KMeans


def extract_dominant_color(player_crop):
    """
    Extract average color from player image
    """
    pixels = player_crop.reshape(-1, 3)
    mean_color = np.mean(pixels, axis=0)
    return mean_color


def classify_teams(colors):
    """
    Cluster players into 2 teams
    """
    kmeans = KMeans(n_clusters=2, random_state=0)
    labels = kmeans.fit_predict(colors)
    return labels
