import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as Image
from sklearn.cluster import KMeans

# 1. Učitaj sliku i pretvori u float opseg
image_path = "imgs/test_1.jpg" # Ovdje mijenjajte od test_1.jpg do test_6.jpg
img = Image.imread(image_path)
img = img.astype(np.float64) / 255

# Transfromiraj sliku u 2D numpy polje (jedan red su RGB komponente)
w, h, d = img.shape
img_array = np.reshape(img, (w*h, d))

# Pronalazak broja jedinstvenih boja
unique_colors = len(np.unique(img_array, axis=0))
print(f"Broj različitih boja u originalnoj slici: {unique_colors}")

# 2. i 3. Primjena algoritma K srednjih vrijednosti
K = 5
km = KMeans(n_clusters=K, init='k-means++', n_init=10, random_state=0)
labels = km.fit_predict(img_array)

# Vrijednost svakog elementa slike zamijeni s pripadajućim centrom
img_array_aprox = km.cluster_centers_[labels]
img_aprox = np.reshape(img_array_aprox, (w, h, d))

# 4. Usporedba i prikaz
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Originalna slika")
plt.imshow(img)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f"Rezultantna slika (K={K})")
plt.imshow(img_aprox)
plt.axis('off')
plt.show()

# 6. Grafički prikaz ovisnosti J o broju grupa K (Lakat metoda)
J_values = []
K_range = range(1, 10) # Testiramo od 1 do 9 grupa
for k_test in K_range:
    km_test = KMeans(n_clusters=k_test, init='k-means++', n_init=5, random_state=0)
    km_test.fit(img_array)
    J_values.append(km_test.inertia_) # Atribut inertia predstavlja vrijednost J

plt.figure()
plt.plot(K_range, J_values, marker='o')
plt.xlabel('Broj grupa K')
plt.ylabel('Vrijednost J (Inertia)')
plt.title('Lakat metoda - pronalaženje optimalnog K')
plt.grid(True)
plt.show()

# 7. Binarne slike svake grupe
plt.figure(figsize=(15, 4))
for i in range(K):
    # Maskiraj piksele koji pripadaju i-toj grupi
    mask = (labels == i).reshape(w, h)
    plt.subplot(1, K, i+1)
    plt.imshow(mask, cmap='gray')
    plt.title(f"Grupa {i+1}")
    plt.axis('off')
plt.show()