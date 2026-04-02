"""
BiLSTM and CNN model architectures for Bitcoin minute trend prediction.

Implements the two prediction models from Table 2 of:
"Boosting Bitcoin Minute Trend Prediction Using the Separation Index"
(Shahsafdari & Kalhor, 2024, arXiv:2406.17083v2)

Model 1 - BiLSTM: Predicts next minute's close price direction (binary: up/down)
Model 2 - CNN: Predicts next minute's close price change magnitude (10 classes)

Uses PyTorch with CUDA GPU support.
"""

import os
import numpy as np
import torch
import torch.nn as nn


def get_device():
    """
    Auto-detect and return the best available device.

    Returns
    -------
    device : torch.device
    device_name : str
        Human-readable description.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return device, f"GPU: {name} ({mem:.1f} GB)"
    else:
        return torch.device("cpu"), "CPU"


# ---------------------------------------------------------------------------
# BiLSTM Model
# ---------------------------------------------------------------------------

class BiLSTMModel(nn.Module):
    """
    BiLSTM for next minute's close price direction prediction.

    Architecture from Table 2:
        - 2 Bidirectional LSTM layers, 64 units each
        - 2 Dropout layers, rate 0.2
        - 1 Dense output layer, 2 units
    """

    def __init__(self, num_features=44, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(64 * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        out = self.dropout(last)
        out = self.fc(out)
        return out


# ---------------------------------------------------------------------------
# CNN Model
# ---------------------------------------------------------------------------

class CNNModel(nn.Module):
    """
    CNN for next minute's close price change magnitude.

    Architecture from Table 2:
        - 5 Conv1D layers, 64 filters, ReLU activation
        - 5 MaxPooling1D layers, pool size 2
        - 2 Dropout layers, rate 0.2
        - 1 Flatten + Dense output layer, 10 units
    """

    def __init__(self, num_features=88, num_classes=10):
        super().__init__()
        layers_list = []
        in_ch = 1
        for i in range(5):
            layers_list.append(nn.Conv1d(in_ch, 64, kernel_size=3, padding=1))
            layers_list.append(nn.ReLU())
            layers_list.append(nn.MaxPool1d(kernel_size=2))
            if i in [1, 3]:
                layers_list.append(nn.Dropout(0.2))
            in_ch = 64

        self.conv_layers = nn.Sequential(*layers_list)
        flat_size = 64 * (num_features // (2 ** 5))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, num_classes),
        )

    def forward(self, x):
        out = self.conv_layers(x)
        out = self.classifier(out)
        return out


# ---------------------------------------------------------------------------
# Builder functions
# ---------------------------------------------------------------------------

def build_bilstm_model(num_features=44, num_classes=2):
    """Build and return a BiLSTM model."""
    return BiLSTMModel(num_features=num_features, num_classes=num_classes)


def build_cnn_model(num_features=88, num_classes=10):
    """Build and return a CNN model."""
    return CNNModel(num_features=num_features, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def get_training_params():
    """Return training hyperparameters from Table 2."""
    return {
        'bilstm': {
            'epochs': 20,
            'batch_size': 80,
            'validation_split': 0.2,
        },
        'cnn': {
            'epochs': 20,
            'batch_size': 32,
            'validation_split': 0.2,
        },
    }


def get_training_callbacks(patience=5):
    """
    Return early stopping config (kept for API compatibility).

    Returns dict instead of Keras callbacks.
    """
    return {'patience': patience}


def train_model(model, X_train, y_train, epochs, batch_size, validation_split,
                learning_rate=0.001, patience=5, device=None):
    """
    Train a PyTorch model with early stopping.

    Parameters
    ----------
    model : nn.Module
    X_train, y_train : np.ndarray
    epochs, batch_size : int
    validation_split : float
    learning_rate : float
    patience : int
    device : torch.device or None

    Returns
    -------
    model : nn.Module (best weights restored)
    history : dict
    """
    if device is None:
        device, _ = get_device()

    model = model.to(device)

    n = len(X_train)
    n_val = int(n * validation_split)
    indices = np.arange(n)
    np.random.shuffle(indices)
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    X_t = torch.tensor(X_train[train_idx], dtype=torch.float32)
    y_t = torch.tensor(y_train[train_idx], dtype=torch.long)
    X_v = torch.tensor(X_train[val_idx], dtype=torch.float32)
    y_v = torch.tensor(y_train[val_idx], dtype=torch.long)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_t, y_t),
        batch_size=batch_size, shuffle=True,
        pin_memory=(device.type == 'cuda'),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(xb)

        train_loss = total_loss / total
        train_acc = correct / total

        model.eval()
        with torch.no_grad():
            v_logits = model(X_v.to(device))
            val_loss = criterion(v_logits, y_v.to(device)).item()
            val_acc = (v_logits.argmax(1) == y_v.to(device)).float().mean().item()

        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['accuracy'].append(train_acc)
        history['val_accuracy'].append(val_acc)

        print(f"  Epoch {epoch+1}/{epochs} - "
              f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
              f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model = model.cpu()
    return model, history


def predict_model(model, X, device=None):
    """Run inference, return predicted class indices as np.ndarray."""
    if device is None:
        device, _ = get_device()
    model = model.to(device).eval()
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32).to(device))
        result = preds.argmax(1).cpu().numpy()
    model.cpu()
    return result


def save_model(model, path):
    """Save model state dict."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(model_class, path, **kwargs):
    """Load model state dict."""
    model = model_class(**kwargs)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model
