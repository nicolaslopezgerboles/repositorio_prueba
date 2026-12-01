# %%

from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
import matplotlib

print(matplotlib.get_backend()) 

# %%
# Generar dataset
X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)

# Visualizar datos
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Dataset MOONS")
plt.show()


# %%
