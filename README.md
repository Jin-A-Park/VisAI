# visAI — Real-Time PyTorch Training Visualizer

Monitor your PyTorch model's training process live in the browser — no extra setup, just a few function calls.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)

---

## Features

- **Loss Tracking** — Train and validation loss plotted in real time
- **Class-wise Accuracy** — Side-by-side train vs. validation accuracy per class
- **Weight Heatmap** — Visualize the weight matrix of any layer across epochs
- **Activation Histogram** — Distribution of neuron activations during training
- **Gradient Norm** — Track gradient norms to detect vanishing/exploding gradients
- **Training Controls** — Start, Stop, and Resume training from the browser dashboard

---

## Demo

<img width="1451" height="696" alt="image" src="https://github.com/user-attachments/assets/6dc58fa0-6d7e-4c0e-bba0-6d554d47bf1d" />

---

## How It Works

```
Your training script  →  in-memory queue  →  visAI server (FastAPI)  →  WebSocket  →  Browser dashboard
```

`visAI.connect()` spins up a local FastAPI server and opens your browser automatically. Each `get_*` call puts data in a queue and returns immediately; the server thread streams the queue to the dashboard via WebSocket, so training does not wait for the browser.

---

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

To use visAI in your own project, copy `visAI.py`, `index.html` and the `static/` folder together into your project directory.

---

## Quick Start

```python
import visAI

# 1. Start the server and open the browser
visAI.connect('127.0.0.1')
visAI.get_log('Training started')

# 2. Inside your training loop
for epoch in range(n_epochs):
    # ... training and validation steps ...

    visAI.get_loss(n_epochs, epoch, train_loss, valid_loss)
    visAI.get_acc(n_epochs, epoch, y_hat_train, y_train, y_hat_valid, y_valid)
    visAI.get_weight(n_epochs, epoch, model.fc3.weight)
    visAI.get_act(n_epochs, epoch, activation_output)
    visAI.get_gradnorm(n_epochs, epoch, grad_norm)

# 3. Shut down the server
visAI.get_log('END')
visAI.disconnect()
```

Open your browser at **http://127.0.0.1:8000** — it launches automatically when you run the script.

---

## API Reference

| Function | Arguments | Description |
|---|---|---|
| `connect(host, port=8000)` | `host: str`, `port: int` | Starts the FastAPI server and opens the dashboard in the browser. Blocks until you click **Start** in the UI. |
| `disconnect()` | — | Sends any data the dashboard has not received yet, then shuts down the server. |
| `get_log(message)` | `message: str` | Sends a log message visible in the browser console. |
| `get_loss(n_epochs, epoch, train_loss, valid_loss)` | `float, float` | Updates the loss line chart. |
| `get_acc(n_epochs, epoch, y_hat_train, y_train, y_hat_valid, y_valid)` | array-like | Computes and sends class-wise accuracy for train and validation sets. |
| `get_weight(n_epochs, epoch, weight_tensor)` | `torch.Tensor` | Sends the weight matrix of a layer as a heatmap. Automatically downsamples large matrices to 15×15. |
| `get_act(n_epochs, epoch, activation_tensor)` | `torch.Tensor` | Sends neuron activation values for histogram display. Accepts any shape. |
| `get_gradnorm(n_epochs, epoch, grad_norm)` | `float` | Sends the gradient norm (L2) of a layer for trend visualization. |

---

## Dashboard Controls

| Button | Action |
|---|---|
| **Start** | Signals the training script to begin. Must be clicked before training proceeds. |
| **Stop** | Pauses the dashboard. Training continues in the background and its data is kept. |
| **Resume** | Sends everything recorded while paused, then continues live. |

---

## Examples

Two complete working examples are included:

**`AI_model_BC.py`** — Binary classification on the Breast Cancer Wisconsin dataset (sklearn)
- 6-layer MLP with LeakyReLU activations
- Binary cross-entropy loss, Adam optimizer
- Early stopping with best-model checkpointing

**`Mnist.py`** — Multi-class classification on MNIST handwritten digits (torchvision)
- 7-layer MLP with LeakyReLU + LogSoftmax
- NLL loss, Adam optimizer
- GPU support via `torch.device('cuda')` if available

---

## Project Structure

```
.
├── visAI.py            # Core library — server, WebSocket, and visualization API
├── AI_model_BC.py      # Example: Breast Cancer binary classification
├── Mnist.py            # Example: MNIST multi-class classification
├── index.html          # Dashboard UI (Vega-Lite charts)
├── static/
│   ├── script.js       # WebSocket client and chart rendering
│   └── style.css       # Dashboard styles
├── tests/              # Regression tests
├── requirements.txt    # Pinned dependencies for the library and examples
└── requirements-dev.txt # Adds what the tests need
```

---

## Requirements

| Package | Purpose |
|---|---|
| `torch` | Model training |
| `fastapi` + `uvicorn` | Local HTTP/WebSocket server |
| `websockets` | WebSocket support for the server |
| `numpy` | Data processing |
| `torchvision` | MNIST example only |
| `scikit-learn` + `pandas` | Breast Cancer example only |
| `vega` + `vega-lite` + `vega-embed` | Chart rendering (loaded via CDN in browser) |

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```
