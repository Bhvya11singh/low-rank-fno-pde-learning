
import numpy as np
import matplotlib.pyplot as plt

# Load the generated dataset
data = np.load("data/processed/darcy32.npz")

X = data["x"]
Y = data["y"]

# Select the first sample
permeability = X[0, :, :, 0]
pressure = Y[0, :, :, 0]

# Display the two fields
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im1 = axes[0].imshow(permeability, origin="lower", cmap="viridis")
axes[0].set_title("Input: Permeability Field")
axes[0].set_xlabel("x-grid")
axes[0].set_ylabel("y-grid")
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(pressure, origin="lower", cmap="plasma")
axes[1].set_title("Target: Pressure Field")
axes[1].set_xlabel("x-grid")
axes[1].set_ylabel("y-grid")
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
plt.savefig("figures/darcy_sample.png", dpi=200)
plt.show()

# Print basic statistics
print("Permeability statistics:")
print("Minimum:", permeability.min())
print("Maximum:", permeability.max())
print("Mean:", permeability.mean())

print("\nPressure statistics:")
print("Minimum:", pressure.min())
print("Maximum:", pressure.max())
print("Mean:", pressure.mean())
