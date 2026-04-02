"""
Tests for BiLSTM and CNN model architectures (PyTorch).

Validates that implementations match the specifications in Table 2:
    BiLSTM: 2 BiLSTM layers (64 units), 2 Dropout (0.2), Dense(2)
    CNN: 5 Conv1D (64 filters), 5 MaxPooling1D (pool=2), 2 Dropout (0.2),
         Flatten, Dense(10)
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from models import (
    build_bilstm_model, build_cnn_model,
    get_training_callbacks, get_training_params,
    BiLSTMModel, CNNModel, train_model, predict_model,
    save_model, load_model, get_device,
)


class TestBiLSTMModel:
    def test_has_2_bilstm_layers(self):
        """Table 2: Number of layers = 2 BiLSTM (via num_layers=2)."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        assert model.lstm.num_layers == 2

    def test_is_bidirectional(self):
        """Table 2: BiLSTM layers are bidirectional."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        assert model.lstm.bidirectional is True

    def test_lstm_hidden_size_64(self):
        """Table 2: Layer size = 64."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        assert model.lstm.hidden_size == 64

    def test_has_dropout(self):
        """Table 2: Dropout Layer, size 0.2."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        assert model.dropout.p == pytest.approx(0.2)
        assert model.lstm.dropout == pytest.approx(0.2)

    def test_dense_output_2_units(self):
        """Table 2: Dense Layer Units = 2."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        assert model.fc.out_features == 2

    def test_output_shape(self):
        """Output should have shape (batch, 2)."""
        model = build_bilstm_model(num_features=44, num_classes=2)
        model.eval()
        X = torch.randn(5, 1, 44)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (5, 2)

    def test_paper_feature_count_44(self):
        """Table 2: Total number of Features = 44."""
        model = build_bilstm_model(num_features=44)
        model.eval()
        X = torch.randn(3, 1, 44)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (3, 2)

    def test_can_train_one_step(self):
        """Verify model can train (smoke test)."""
        model = build_bilstm_model(num_features=10, num_classes=2)
        X = np.random.randn(20, 1, 10).astype(np.float32)
        y = np.random.randint(0, 2, size=20)
        model, history = train_model(
            model, X, y, epochs=1, batch_size=10,
            validation_split=0.2, device=torch.device('cpu'),
        )
        assert 'loss' in history
        assert len(history['loss']) == 1


class TestCNNModel:
    def test_has_5_conv1d_layers(self):
        """Table 2: Number of layers = 5 Conv1D."""
        model = build_cnn_model(num_features=88, num_classes=10)
        conv_layers = [m for m in model.conv_layers if isinstance(m, nn.Conv1d)]
        assert len(conv_layers) == 5

    def test_conv1d_filters_64(self):
        """Table 2: Layer size = 64."""
        model = build_cnn_model(num_features=88, num_classes=10)
        conv_layers = [m for m in model.conv_layers if isinstance(m, nn.Conv1d)]
        for cl in conv_layers:
            assert cl.out_channels == 64

    def test_conv1d_relu_activation(self):
        """Table 2: Activation Function = ReLU."""
        model = build_cnn_model(num_features=88, num_classes=10)
        relu_layers = [m for m in model.conv_layers if isinstance(m, nn.ReLU)]
        assert len(relu_layers) == 5

    def test_has_5_maxpooling_layers(self):
        """Table 2: 5 MaxPooling1D, pool size 2."""
        model = build_cnn_model(num_features=88, num_classes=10)
        pool_layers = [m for m in model.conv_layers if isinstance(m, nn.MaxPool1d)]
        assert len(pool_layers) == 5
        for pl in pool_layers:
            assert pl.kernel_size == 2

    def test_has_2_dropout_layers(self):
        """Table 2: 2 Dropout layers, size 0.2."""
        model = build_cnn_model(num_features=88, num_classes=10)
        dropout_layers = [m for m in model.conv_layers if isinstance(m, nn.Dropout)]
        assert len(dropout_layers) == 2
        for dl in dropout_layers:
            assert dl.p == pytest.approx(0.2)

    def test_has_flatten_layer(self):
        """Table 2: Flatten Layer = 1."""
        model = build_cnn_model(num_features=88, num_classes=10)
        flatten_layers = [m for m in model.classifier if isinstance(m, nn.Flatten)]
        assert len(flatten_layers) == 1

    def test_dense_output_10_units(self):
        """Table 2: Dense Layer Units = 10."""
        model = build_cnn_model(num_features=88, num_classes=10)
        linear_layers = [m for m in model.classifier if isinstance(m, nn.Linear)]
        assert linear_layers[-1].out_features == 10

    def test_output_shape(self):
        """Output should have shape (batch, 10)."""
        model = build_cnn_model(num_features=88, num_classes=10)
        model.eval()
        X = torch.randn(5, 1, 88)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (5, 10)

    def test_paper_feature_count_88(self):
        """Table 2: Total number of Features = 88."""
        model = build_cnn_model(num_features=88)
        model.eval()
        X = torch.randn(3, 1, 88)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (3, 10)

    def test_can_train_one_step(self):
        """Verify model can train (smoke test)."""
        model = build_cnn_model(num_features=88, num_classes=10)
        X = np.random.randn(20, 1, 88).astype(np.float32)
        y = np.random.randint(0, 10, size=20)
        model, history = train_model(
            model, X, y, epochs=1, batch_size=10,
            validation_split=0.2, device=torch.device('cpu'),
        )
        assert 'loss' in history
        assert len(history['loss']) == 1


class TestTrainingCallbacks:
    def test_early_stopping_patience(self):
        """Table 2: Early Stopping patience = 5."""
        config = get_training_callbacks(patience=5)
        assert config['patience'] == 5


class TestTrainingParams:
    def test_bilstm_params(self):
        """Table 2: BiLSTM epochs=20, batch_size=80, val_split=0.2."""
        params = get_training_params()
        assert params['bilstm']['epochs'] == 20
        assert params['bilstm']['batch_size'] == 80
        assert params['bilstm']['validation_split'] == pytest.approx(0.2)

    def test_cnn_params(self):
        """Table 2: CNN epochs=20, batch_size=32, val_split=0.2."""
        params = get_training_params()
        assert params['cnn']['epochs'] == 20
        assert params['cnn']['batch_size'] == 32
        assert params['cnn']['validation_split'] == pytest.approx(0.2)


class TestModelSaving:
    def test_save_and_load_bilstm(self, tmp_path):
        """Test BiLSTM model can be saved and loaded."""
        model = build_bilstm_model(num_features=10, num_classes=2)
        path = str(tmp_path / "bilstm.pt")
        save_model(model, path)
        loaded = load_model(BiLSTMModel, path, num_features=10, num_classes=2)
        # Verify same weights
        X = torch.randn(3, 1, 10)
        model.eval()
        loaded.eval()
        with torch.no_grad():
            assert torch.allclose(model(X), loaded(X))

    def test_save_and_load_cnn(self, tmp_path):
        """Test CNN model can be saved and loaded."""
        model = build_cnn_model(num_features=64, num_classes=10)
        path = str(tmp_path / "cnn.pt")
        save_model(model, path)
        loaded = load_model(CNNModel, path, num_features=64, num_classes=10)
        X = torch.randn(3, 1, 64)
        model.eval()
        loaded.eval()
        with torch.no_grad():
            assert torch.allclose(model(X), loaded(X))


class TestGPUDetection:
    def test_get_device_returns_tuple(self):
        """get_device should return (device, name_string)."""
        device, name = get_device()
        assert isinstance(device, torch.device)
        assert isinstance(name, str)
        assert len(name) > 0
