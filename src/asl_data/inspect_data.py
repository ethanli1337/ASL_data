from datasets import load_dataset
import matplotlib.pyplot as plt 
import numpy as np

dataset = load_dataset("Voxel51/American-Sign-Language-MNIST")

# print(dataset["train"][0]["image"])
# print(dataset["train"].features["label"].int2str(0))

# plt.imshow(dataset["train"][0]["image"], cmap="gray")
# plt.show()

image = np.array(dataset["train"][0]["image"])

print(image.shape)
print(image.min(), image.max())
