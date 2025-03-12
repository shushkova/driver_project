from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
import numpy as np

if __name__ == '__main__':

    a = np.random.random(100)
    b = np.random.random(200)

    distance, path = fastdtw(a, b, dist=euclidean)
    print(f"DTW Distance: {distance}")