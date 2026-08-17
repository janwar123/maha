# Q5 — Multilayer Perceptron (MLP) with Backpropagation

Fully-connected neural network built **from scratch with NumPy**, with
**manual backpropagation** (no autograd). Trains on **MNIST** digits.

## Setup (VS Code terminal)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## Run

```bash
python mlp_mnist.py
```

Just click "Run Python File" in VS Code, or run the command above.
No GUI/window pops up — everything is saved into the `outputs/` folder.

## What it does

- Loads MNIST (60,000 train / 10,000 test images, 28x28 grayscale digits)
  automatically via `tensorflow.keras.datasets.mnist` (one-time ~11MB
  download, cached after that). If TensorFlow/internet isn't available,
  it automatically falls back to sklearn's small built-in digit dataset
  so the script still runs.
- Architecture: `784 → 128 → 64 → 10` (ReLU hidden layers, Softmax output).
- Trains for 30 epochs with mini-batch gradient descent, manually
  implemented forward pass, backprop, and weight updates (see `MLP`
  class in `mlp_mnist.py` — no PyTorch/TensorFlow used for the math).
- Prints loss + train/test accuracy every epoch to the terminal.

## Outputs (in `outputs/` folder, generated after running)

| File | What it shows |
|---|---|
| `loss_curve.png` | Training loss over epochs |
| `accuracy_curve.png` | Train vs test accuracy over epochs |
| `confusion_matrix.png` | Per-digit confusion matrix on test set |
| `sample_predictions.png` | 16 random test digits with **Predicted (P)** vs **Actual (A)** label — green = correct, red = wrong, so you can visually identify how the model is doing |
| `mlp_weights.npz` | Saved trained weights/biases |

## Tuning (optional)

In `mlp_mnist.py`, inside `if __name__ == "__main__":`
- Change hidden layer sizes: `MLP([input_dim, 128, 64, num_classes], lr=0.2)`
- Change `epochs=30`, `batch_size=128` in the `train(...)` call.

Expect ~97-98% test accuracy on real MNIST with the default settings.
