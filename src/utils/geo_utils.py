import numpy as np


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def gaussian_kernel(dist_km: float, sigma_km: float = 1.0) -> float:
    return np.exp(-(dist_km ** 2) / (2 * sigma_km ** 2))


def build_distance_adjacency(lats: np.ndarray, lons: np.ndarray, sigma_km: float = 1.0, threshold_km: float = 3.0) -> np.ndarray:
    """
    Build Gaussian-kernel distance adjacency matrix.
    Entries below threshold are zeroed out.
    """
    N = len(lats)
    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(i + 1, N):
            d = haversine_distance(lats[i], lons[i], lats[j], lons[j])
            if d <= threshold_km:
                w = gaussian_kernel(d, sigma_km)
                A[i, j] = w
                A[j, i] = w
    np.fill_diagonal(A, 1.0)
    return A
