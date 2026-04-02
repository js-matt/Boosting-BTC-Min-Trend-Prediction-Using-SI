"""
BiLSTM and CNN model architectures for Bitcoin minute trend prediction.

Implements the two prediction models from Table 2 of:
"Boosting Bitcoin Minute Trend Prediction Using the Separation Index"
(Shahsafdari & Kalhor, 2024, arXiv:2406.17083v2)

Model 1 - BiLSTM: Predicts next minute's close price direction (binary: up/down)
Model 2 - CNN: Predicts next minute's close price change magnitude (10 classes)
"""

import os
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks

    HAS_TF = True
except ImportError:
    HAS_TF = False


def configure_device():
    """
    Configure TensorFlow to use GPU if available, otherwise optimize CPU.

    GPU: enables memory growth to avoid OOM, uses mixed precision for speed.
    CPU: enables oneDNN optimizations and XLA JIT compilation.

    Returns
    -------
    device_name : str
        Description of the device being used.
    """
    if not HAS_TF:
        return "TensorFlow not available"

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        return f"GPU: {len(gpus)} device(s) - {gpus[0].name}"
    else:
        os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '1')
        tf.config.optimizer.set_jit(True)
        return "CPU with oneDNN + XLA JIT"


def build_bilstm_model(num_features=44, num_classes=2, timesteps=1, learning_rate=0.001):
    """
    Build the BiLSTM model for next minute's close price direction prediction.

    Architecture from Table 2:
        - 2 Bidirectional LSTM layers, 128 units each
        - 2 Dropout layers, rate 0.2
        - BatchNormalization after each BiLSTM
        - 1 Dense output layer, 2 units (softmax for binary classification)
        - Loss: Categorical Crossentropy
        - Optimizer: Adam with configurable learning rate

    Parameters
    ----------
    num_features : int
        Number of input features (default 44 as per paper).
    num_classes : int
        Number of output classes (default 2: up/down).
    timesteps : int
        Number of timesteps in the lookback window (default 1).
    learning_rate : float
        Adam optimizer learning rate.

    Returns
    -------
    model : tf.keras.Model
        Compiled BiLSTM model.
    """
    if not HAS_TF:
        raise ImportError("TensorFlow is required to build models")

    model = models.Sequential([
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True),
            input_shape=(timesteps, num_features)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=False)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_cnn_model(num_features=88, num_classes=10, learning_rate=0.001):
    """
    Build the CNN model for next minute's close price change magnitude.

    Architecture from Table 2:
        - 5 Conv1D layers, 64 filters, ReLU activation
        - 5 MaxPooling1D layers, pool size 2
        - 2 Dropout layers, rate 0.2
        - 1 Flatten layer
        - 1 Dense output layer, 10 units (softmax for 10-class classification)
        - Loss: Categorical Crossentropy
        - Optimizer: Adam

    Magnitude classes (Section 3.2.2):
        - Classes 0-4: negative price changes (decreasing magnitude)
        - Classes 5-9: positive price changes (increasing magnitude)
        - Classes 0 and 9: extreme changes outside normal intervals

    The paper uses 88 total features (22 base features + 66 lagged features
    from 1-, 2-, and 3-minute lags).

    Parameters
    ----------
    num_features : int
        Number of input features (default 88 as per paper).
    num_classes : int
        Number of output classes (default 10 magnitude intervals).

    Returns
    -------
    model : tf.keras.Model
        Compiled CNN model.
    """
    if not HAS_TF:
        raise ImportError("TensorFlow is required to build models")

    model = models.Sequential()
    model.add(layers.Input(shape=(num_features, 1)))

    for i in range(5):
        model.add(layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'))
        model.add(layers.MaxPooling1D(pool_size=2))
        if i in [1, 3]:  # 2 Dropout layers distributed across the network
            model.add(layers.Dropout(0.2))

    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def get_training_callbacks(patience=5):
    """
    Get training callbacks as specified in Table 2.

    Early stopping monitors validation loss with patience of 5 epochs,
    restoring the best weights.

    Parameters
    ----------
    patience : int
        Number of epochs with no improvement before stopping (default 5).

    Returns
    -------
    callbacks_list : list
        List of Keras callbacks.
    """
    if not HAS_TF:
        raise ImportError("TensorFlow is required")

    return [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=0
        )
    ]


def get_training_params():
    """
    Return a dict of training hyperparameters from Table 2.

    Returns
    -------
    params : dict
        Dictionary with keys for BiLSTM and CNN training parameters.
    """
    return {
        'bilstm': {
            'epochs': 50,
            'batch_size': 128,
            'validation_split': 0.2,
        },
        'cnn': {
            'epochs': 50,
            'batch_size': 64,
            'validation_split': 0.2,
        }
    }
