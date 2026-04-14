import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.cluster import KMeans

def generate_data(n_samples, flagc):
    # 3 grupe
    if flagc == 1:
        random_state = 365
        X,y = make_blobs(n_samples=n_samples, random_state=random_state)
    # 3 grupe (s transformacijom)
    elif flagc == 2:
        random_state = 148
        X,y = make_blobs(n_samples=n_samples, random_state=random_state)
        transformation = [[0.60834549, -0.63667341], [-0.40887718, 0.85253229]]
        X = np.dot(X, transformation)
    # 4 grupe različitih standardnih devijacija
    elif flagc == 3:
        random_state = 148
        X, y = make_blobs(n_samples=n_samples,
                        centers = 4,
                        cluster_std=np.array([1.0, 2.5, 0.5, 3.0]),
                        random_state=random_state)
    # 2 grupe (kružnice)
    elif flagc == 4:
        X, y = make_circles(n_samples=n_samples, factor=.5, noise=.05)
    # 2 grupe (polumjeseci) 
    elif flagc == 5:
        X, y = make_moons(n_samples=n_samples, noise=.05)
    else:
        X = []
    return X

# Petlja koja prolazi kroz svih 5 načina generiranja i vizualizira rješenje
for flag in range(1, 6):
    X = generate_data(500, flag)
    
    # Odabir optimalnog K na temelju vizualne analize
    if flag in [1, 2]:
        k = 3
    elif flag == 3:
        k = 4
    else:
        k = 2
        
    # Inicijalizacija algoritma K srednjih vrijednosti
    km = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=0)
    
    # Pokretanje grupiranja primjera
    km.fit(X)
    
    # Dodjeljivanje grupe svakom primjeru
    labels = km.predict(X)
    
    # Prikaz primjera
    plt.figure()
    plt.scatter(X[:,0], X[:,1], c=labels, cmap='viridis', edgecolor='k')
    plt.scatter(km.cluster_centers_[:,0], km.cluster_centers_[:,1], marker='x', s=200, c='red') # Centri
    plt.xlabel('$x_1$')
    plt.ylabel('$x_2$')
    plt.title(f'K-means grupiranje (flag={flag}, K={k})')
    plt.show()