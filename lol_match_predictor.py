"""Final Project: League of Legends Match Predictor (logistic regression in PyTorch).

Predicts whether a match is won (1) or lost (0) from in-game statistics.
Covers tasks 1-8 of the assignment; each is marked with "# TASK n".
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_URL = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain."
            "cloud/rk7VDaPjMp1h5VXS-cUyMg/league-of-legends-data-large.csv")
MODEL_PATH = "lol_logistic_regression_model.pth"
EPOCHS = 1000
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- TASK 1
data = pd.read_csv(DATA_URL)
X = data.drop("win", axis=1)
y = data["win"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)
input_dim = X_train.shape[1]


# ---------------------------------------------------------------- TASK 2
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))


criterion = nn.BCELoss()


# ---------------------------------------------------------------- TASK 3
def train_model(model, optimizer, epochs=EPOCHS, print_every=100):
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()
        if print_every and (epoch + 1) % print_every == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")
    return model


def evaluate(model, X, y, threshold=0.5):
    model.eval()
    with torch.no_grad():
        probs = model(X)
        preds = (probs >= threshold).float()
    return (preds == y).float().mean().item(), probs, preds


model = LogisticRegressionModel(input_dim)
train_model(model, optim.SGD(model.parameters(), lr=0.01))
print(f"Training accuracy: {evaluate(model, X_train, y_train)[0]:.2%}")
print(f"Test accuracy:     {evaluate(model, X_test, y_test)[0]:.2%}")

# ---------------------------------------------------------------- TASK 4
torch.manual_seed(SEED)
model = LogisticRegressionModel(input_dim)
train_model(model, optim.SGD(model.parameters(), lr=0.01, weight_decay=0.01))  # L2
train_acc, _, _ = evaluate(model, X_train, y_train)
test_acc, test_probs, test_preds = evaluate(model, X_test, y_test)
print(f"Training accuracy (L2): {train_acc:.2%}")
print(f"Test accuracy (L2):     {test_acc:.2%}")

# ---------------------------------------------------------------- TASK 5
y_true = y_test.numpy().ravel()
y_pred = test_preds.numpy().ravel()
y_score = test_probs.numpy().ravel()
classes = ["Loss", "Win"]

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(range(2), classes)
plt.yticks(range(2), classes)
for i, j in itertools.product(range(2), range(2)):
    plt.text(j, i, cm[i, j], ha="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.show()

print("Classification Report:\n", classification_report(y_true, y_pred, target_names=classes))

fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.legend(loc="lower right")
plt.show()

# ---------------------------------------------------------------- TASK 6
torch.save(model.state_dict(), MODEL_PATH)
loaded_model = LogisticRegressionModel(input_dim)
loaded_model.load_state_dict(torch.load(MODEL_PATH))
print(f"Test accuracy of loaded model: {evaluate(loaded_model, X_test, y_test)[0]:.2%}")

# ---------------------------------------------------------------- TASK 7
results = {}
for lr in [0.01, 0.05, 0.1]:
    torch.manual_seed(SEED)
    tuned = LogisticRegressionModel(input_dim)
    train_model(tuned, optim.SGD(tuned.parameters(), lr=lr, weight_decay=0.01), epochs=100, print_every=0)
    results[lr] = evaluate(tuned, X_test, y_test)[0]
    print(f"Learning rate: {lr:<5} -> Test accuracy: {results[lr]:.2%}")
best_lr = max(results, key=results.get)
print(f"Best learning rate: {best_lr} with test accuracy: {results[best_lr]:.2%}")

# ---------------------------------------------------------------- TASK 8
importance = pd.DataFrame({"Feature": X.columns, "Importance": model.linear.weight.data.numpy().flatten()})
importance = importance.sort_values(by="Importance", key=abs, ascending=False).reset_index(drop=True)
print(importance)

plt.figure(figsize=(10, 6))
plt.bar(importance["Feature"], importance["Importance"])
plt.xlabel("Features")
plt.ylabel("Importance (weight)")
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
