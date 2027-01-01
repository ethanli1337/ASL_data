from datasets import load_dataset, concatenate_datasets
import matplotlib.pyplot as plt 
import numpy as np
from collections import Counter
from datasets import load_from_disk
import torch
from torch.utils.data import TensorDataset, DataLoader

seed = 42
torch.manual_seed(seed)

# dataset = load_dataset("Voxel51/American-Sign-Language-MNIST")

# print(dataset["train"][0]["image"])
# print(dataset["train"].features["label"].int2str(0))

# plt.imshow(dataset["train"][0]["image"], cmap="gray")
# plt.show()

# image = np.array(dataset["train"][0]["image"])

# print(image.shape)
# print(image.min(), image.max())

# labels = dataset["train"]["label"]

# test_labels = dataset["test"]["label"]

# print(Counter(test_labels))

# train_classes = set(dataset["train"]["label"])
# test_classes = set(dataset["test"]["label"])

# print("Shared classes:", len(train_classes.intersection(test_classes)))

# full_dataset = concatenate_datasets([dataset["train"], dataset["test"]])


# splits = full_dataset.train_test_split(
#     test_size=0.2,
#     seed=42,
#     stratify_by_column="label"
# )

# train_dataset = splits["train"]
# test_dataset = splits["test"]

# train_dataset.save_to_disk("data/train")
# test_dataset.save_to_disk("data/test")

train_dataset = load_from_disk("data/train")
test_dataset = load_from_disk("data/test")

X_train = np.array([np.array(img) for img in train_dataset["image"]])
y_train = np.array(train_dataset["label"])

X_test = np.array([np.array(img) for img in test_dataset["image"]])
y_test = np.array(test_dataset["label"])

X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

X_train = X_train.unsqueeze(1)
X_test = X_test.unsqueeze(1)

train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
