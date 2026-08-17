"""
Q5. Multilayer Perceptron (MLP) with Backpropagation
-----------------------------------------------------
Objective : Implement a fully connected neural network FROM SCRATCH using NumPy.
Tasks:
    i.   Build a feedforward MLP to classify MNIST digits.
    ii.  Implement backpropagation manually (no autograd used).
    iii. Evaluate training loss and accuracy.

Extra (for viva / report):
    - Saves loss & accuracy curves as PNG images.
    - Saves a confusion matrix image.
    - Saves a grid of sample test images with predicted vs actual labels,
      so you can visually verify the model's predictions.
    - Saves trained weights to disk.

No GUI is used anywhere — everything is written to the "outputs/" folder
as .png / .npz files, so this runs fine from a plain terminal or VS Code
"Run Python File" button.

Run:
    python mlp_mnist.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend -> no GUI window needed
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# 1. DATA LOADING
# --------------------------------------------------------------------------
def load_mnist():
    """
    Loads the MNIST handwritten-digit dataset (60,000 train / 10,000 test).
    Uses tensorflow.keras only as a convenient dataset downloader (11 MB,
    one-time download) — the actual neural network below does NOT use
    TensorFlow at all, it is pure NumPy.

    If TensorFlow isn't installed / no internet, falls back automatically
    to sklearn's built-in "digits" dataset (8x8 images, 1797 samples) so
    the script always runs end-to-end.
    """
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        print(f"Loaded real MNIST: {X_train.shape[0]} train, {X_test.shape[0]} test images (28x28).")
    except Exception as e:
        print(f"[Info] Could not load MNIST via TensorFlow ({e}).")
        print("[Info] Falling back to sklearn's built-in 'digits' dataset (8x8 images).")
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        digits = load_digits()
        X = digits.images
        y = digits.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    X_train = X_train.reshape(X_train.shape[0], -1).astype(np.float64) / X_train.max()
    X_test = X_test.reshape(X_test.shape[0], -1).astype(np.float64) / X_test.max()
    y_train = y_train.astype(int)
    y_test = y_test.astype(int)
    return X_train, y_train, X_test, y_test


def one_hot(y, num_classes):
    out = np.zeros((y.shape[0], num_classes))
    out[np.arange(y.shape[0]), y] = 1
    return out


# --------------------------------------------------------------------------
# 2. THE MLP — forward pass, manual backprop, weight update, all from scratch
# --------------------------------------------------------------------------
class MLP:
    def __init__(self, layer_sizes, lr=0.1):
        """
        layer_sizes: e.g. [784, 128, 64, 10]
                     -> input layer 784, two hidden layers, output layer 10
        Hidden layers use ReLU, output layer uses Softmax (multi-class).
        Loss: categorical cross-entropy.
        Weight init: Xavier/Glorot uniform (keeps gradients well-scaled).
        """
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.weights, self.biases = [], []
        for i in range(len(layer_sizes) - 1):
            limit = np.sqrt(6 / (layer_sizes[i] + layer_sizes[i + 1]))
            W = np.random.uniform(-limit, limit, (layer_sizes[i], layer_sizes[i + 1]))
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(W)
            self.biases.append(b)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_deriv(x):
        return (x > 0).astype(float)

    @staticmethod
    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=1, keepdims=True)

    def forward(self, X):
        """Forward pass. Caches activations (a) and pre-activations (z) for backprop."""
        self.a = [X]
        self.z = []
        for i in range(len(self.weights) - 1):
            z = self.a[-1] @ self.weights[i] + self.biases[i]
            self.z.append(z)
            self.a.append(self.relu(z))
        z_out = self.a[-1] @ self.weights[-1] + self.biases[-1]
        self.z.append(z_out)
        out = self.softmax(z_out)
        self.a.append(out)
        return out

    def backward(self, y_true_onehot):
        """
        Manual backpropagation (chain rule), no autograd.
        For softmax + cross-entropy, dL/dz_out simplifies neatly to (y_pred - y_true).
        """
        m = y_true_onehot.shape[0]
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        dz = self.a[-1] - y_true_onehot                     # dL/dz at output layer
        for i in reversed(range(len(self.weights))):
            grads_w[i] = self.a[i].T @ dz / m
            grads_b[i] = np.sum(dz, axis=0, keepdims=True) / m
            if i != 0:
                da = dz @ self.weights[i].T                 # propagate error backward
                dz = da * self.relu_deriv(self.z[i - 1])     # apply ReLU derivative

        for i in range(len(self.weights)):                  # gradient descent update
            self.weights[i] -= self.lr * grads_w[i]
            self.biases[i] -= self.lr * grads_b[i]

    @staticmethod
    def compute_loss(y_pred, y_true_onehot):
        eps = 1e-9
        m = y_true_onehot.shape[0]
        return -np.sum(y_true_onehot * np.log(y_pred + eps)) / m

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


# --------------------------------------------------------------------------
# 3. TRAINING LOOP (mini-batch gradient descent)
# --------------------------------------------------------------------------
def train(model, X_train, y_train_onehot, y_train_labels, X_test, y_test,
          epochs=30, batch_size=128):
    history = {"loss": [], "train_acc": [], "test_acc": []}
    n = X_train.shape[0]

    for epoch in range(epochs):
        # simple learning-rate decay for smoother, more stable convergence
        model.lr = model.lr * 0.98 if epoch > 0 else model.lr

        perm = np.random.permutation(n)
        X_shuf, y_shuf = X_train[perm], y_train_onehot[perm]
        epoch_losses = []

        for start in range(0, n, batch_size):
            end = start + batch_size
            Xb, yb = X_shuf[start:end], y_shuf[start:end]
            out = model.forward(Xb)
            epoch_losses.append(model.compute_loss(out, yb))
            model.backward(yb)

        train_acc = np.mean(model.predict(X_train) == y_train_labels)
        test_acc = np.mean(model.predict(X_test) == y_test)
        avg_loss = float(np.mean(epoch_losses))

        history["loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        print(f"Epoch {epoch+1:2d}/{epochs} | loss: {avg_loss:.4f} | "
              f"train_acc: {train_acc:.4f} | test_acc: {test_acc:.4f}")

    return history


# --------------------------------------------------------------------------
# 4. VISUALIZATIONS (saved as images — no GUI popups)
# --------------------------------------------------------------------------
def plot_history(history):
    plt.figure()
    plt.plot(history["loss"])
    plt.title("Training Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(alpha=0.3)
    plt.savefig(f"{OUTPUT_DIR}/loss_curve.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(history["train_acc"], label="Train accuracy")
    plt.plot(history["test_acc"], label="Test accuracy")
    plt.title("Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{OUTPUT_DIR}/accuracy_curve.png", dpi=150)
    plt.close()


def plot_confusion(y_test, y_pred, num_classes):
    cm = confusion_matrix(y_test, y_pred, labels=range(num_classes))
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (Test Set)")
    plt.colorbar()
    plt.xticks(range(num_classes))
    plt.yticks(range(num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def plot_sample_predictions(X_test, y_test, y_pred, img_shape, n=16):
    """Grid of sample digit images with predicted (P) vs actual (A) label,
    green title = correct, red title = wrong. Lets you visually identify
    exactly which digits the model gets right/wrong."""
    plt.figure(figsize=(8, 8))
    idxs = np.random.choice(len(X_test), n, replace=False)
    for i, idx in enumerate(idxs):
        plt.subplot(4, 4, i + 1)
        plt.imshow(X_test[idx].reshape(img_shape), cmap="gray")
        correct = y_pred[idx] == y_test[idx]
        plt.title(f"P:{y_pred[idx]}  A:{y_test[idx]}",
                  color=("green" if correct else "red"), fontsize=10)
        plt.axis("off")
    plt.suptitle("Sample Test Predictions (Predicted vs Actual)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/sample_predictions.png", dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# 5. MAIN
# --------------------------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    num_classes = 10
    y_train_onehot = one_hot(y_train, num_classes)
    input_dim = X_train.shape[1]
    img_side = int(round(np.sqrt(input_dim)))

    # 784 -> 128 -> 64 -> 10  (tune these if you like)
    model = MLP([input_dim, 128, 64, num_classes], lr=0.2)

    history = train(model, X_train, y_train_onehot, y_train, X_test, y_test,
                     epochs=30, batch_size=128)

    y_pred = model.predict(X_test)
    final_test_acc = np.mean(y_pred == y_test)
    print(f"\nFinal test accuracy: {final_test_acc*100:.2f}%")

    plot_history(history)
    plot_confusion(y_test, y_pred, num_classes)
    plot_sample_predictions(X_test, y_test, y_pred, (img_side, img_side))

    np.savez(f"{OUTPUT_DIR}/mlp_weights.npz",
             **{f"W{i}": w for i, w in enumerate(model.weights)},
             **{f"b{i}": b for i, b in enumerate(model.biases)})

    print(f"\nAll done. Check the '{OUTPUT_DIR}' folder for:")
    print("  - loss_curve.png")
    print("  - accuracy_curve.png")
    print("  - confusion_matrix.png")
    print("  - sample_predictions.png   <- predicted vs actual digit images")
    print("  - mlp_weights.npz          <- trained weights")
