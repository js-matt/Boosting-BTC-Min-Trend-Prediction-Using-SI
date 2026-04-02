"""
Feature engineering for Bitcoin minute trend prediction.

Computes the technical indicators from Table 1 of the paper:
    EMA_8, EMA_100, EMA_50, EMA_200, CTI, CTI_40, CRSI, R_96, R_480,
    H1_prc_change_5, ROC, RSI, CMF, T3, EWO, Low_5, Safe_dump_50,
    Weighted_price

Then creates lagged features (1, 2, 3 minute shifts) and labels.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Individual Technical Indicators (Table 1)
# ---------------------------------------------------------------------------

def ema(series, period):
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series, period=14):
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def williams_r(high, low, close, period):
    """Williams %R."""
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    wr = -100 * (highest - close) / (highest - lowest).replace(0, np.nan)
    return wr


def roc(series, period=1):
    """Rate of Change."""
    return series.pct_change(periods=period) * 100


def cmf(high, low, close, volume, period=20):
    """Chaikin Money Flow."""
    mfv_num = ((close - low) - (high - close))
    mfv_den = (high - low).replace(0, np.nan)
    mfv = (mfv_num / mfv_den) * volume
    return mfv.rolling(period).sum() / volume.rolling(period).sum()


def cti(close, period=12):
    """
    Correlation Trend Indicator.
    Linear regression correlation (Pearson r) of close vs. time index.
    """
    def _corr(x):
        n = len(x)
        if n < 2:
            return 0.0
        t = np.arange(n, dtype=float)
        r = np.corrcoef(t, x)[0, 1]
        return r if np.isfinite(r) else 0.0
    return close.rolling(period).apply(_corr, raw=True)


def connors_rsi(close, rsi_period=3, streak_period=2, rank_period=100):
    """
    Connors RSI = average of:
        1) RSI of close
        2) RSI of streak (consecutive up/down days)
        3) Percent rank of 1-period ROC
    """
    # Component 1: RSI of close
    rsi1 = rsi(close, rsi_period)

    # Component 2: Streak (vectorized)
    diff = close.diff()
    up = (diff > 0).astype(int)
    down = (diff < 0).astype(int)
    no_change = (diff == 0).astype(int)

    streak = pd.Series(0.0, index=close.index)
    for i in range(1, len(close)):
        if up.iloc[i]:
            prev = streak.iloc[i - 1]
            streak.iloc[i] = (prev + 1) if prev > 0 else 1
        elif down.iloc[i]:
            prev = streak.iloc[i - 1]
            streak.iloc[i] = (prev - 1) if prev < 0 else -1
        else:
            streak.iloc[i] = 0
    rsi2 = rsi(streak, streak_period)

    # Component 3: Percent rank of 1-period ROC
    roc1 = close.pct_change()
    pct_rank = roc1.rolling(rank_period, min_periods=1).rank(pct=True) * 100

    return (rsi1 + rsi2 + pct_rank) / 3


def t3(close, period=5, vfactor=0.7):
    """Triple Exponential Moving Average (T3)."""
    e1 = ema(close, period)
    e2 = ema(e1, period)
    e3 = ema(e2, period)
    e4 = ema(e3, period)
    e5 = ema(e4, period)
    e6 = ema(e5, period)
    c1 = -vfactor ** 3
    c2 = 3 * vfactor ** 2 + 3 * vfactor ** 3
    c3 = -6 * vfactor ** 2 - 3 * vfactor - 3 * vfactor ** 3
    c4 = 1 + 3 * vfactor + vfactor ** 3 + 3 * vfactor ** 2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def ewo(close, fast=5, slow=35):
    """Elliott Wave Oscillator (EMA fast - EMA slow)."""
    return ema(close, fast) - ema(close, slow)


def vwap(close, volume):
    """Volume Weighted Average Price (cumulative)."""
    cum_vol = volume.cumsum()
    cum_pv = (close * volume).cumsum()
    return cum_pv / cum_vol.replace(0, np.nan)


def bollinger_bands(close, period=20, num_std=2):
    """Bollinger Bands: returns %B (position within bands) and bandwidth."""
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    bandwidth = (upper - lower) / sma.replace(0, np.nan) * 100
    return pct_b, bandwidth


def macd(close, fast=12, slow=26, signal=9):
    """MACD: returns MACD line (relative), signal line, and histogram."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = (ema_fast - ema_slow) / close * 100
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def atr(high, low, close, period=14):
    """Average True Range (relative to close)."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return (tr.rolling(period).mean() / close) * 100


def stochastic(high, low, close, k_period=14, d_period=3):
    """Stochastic Oscillator: %K and %D."""
    lowest = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def obv_pct(close, volume, period=20):
    """On-Balance Volume rate of change."""
    direction = np.sign(close.diff())
    obv = (direction * volume).cumsum()
    return obv.pct_change(period) * 100


# ---------------------------------------------------------------------------
# Build all features (Table 1)
# ---------------------------------------------------------------------------

def compute_features(df):
    """
    Compute all technical indicators from Table 1.

    OHLCV values are converted to percentage returns to ensure stationarity
    and prevent raw price magnitudes (~$80K+) from dominating normalization.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data with columns: open, high, low, close, volume.

    Returns
    -------
    features : pd.DataFrame
        DataFrame with returns-based OHLCV + all technical indicators.
    """
    # Interpolate missing values (paper Section 2.2.2: "interpolation has been utilized")
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear")

    f = pd.DataFrame(index=df.index)

    # OHLC as returns / relative values (4 features, no volume_ret to match paper's 22 base)
    f["close_ret"] = df["close"].pct_change() * 100
    f["open_ret"] = (df["open"] / df["close"].shift(1) - 1) * 100
    f["high_ret"] = (df["high"] / df["close"] - 1) * 100
    f["low_ret"] = (df["low"] / df["close"] - 1) * 100

    # Table 1 indicators (18 features) - these are already relative/bounded
    f["EMA_8"] = (ema(df["close"], 8) / df["close"] - 1) * 100
    f["EMA_50"] = (ema(df["close"], 50) / df["close"] - 1) * 100
    f["EMA_100"] = (ema(df["close"], 100) / df["close"] - 1) * 100
    f["EMA_200"] = (ema(df["close"], 200) / df["close"] - 1) * 100
    f["CTI"] = cti(df["close"], 12)
    f["CTI_40"] = cti(df["close"], 40)
    f["CRSI"] = connors_rsi(df["close"])
    f["R_96"] = williams_r(df["high"], df["low"], df["close"], 96)
    f["R_480"] = williams_r(df["high"], df["low"], df["close"], 480)
    f["H1_prc_change_5"] = df["high"].pct_change(5) * 100
    f["ROC"] = roc(df["close"])
    f["RSI"] = rsi(df["close"], 14)
    f["CMF"] = cmf(df["high"], df["low"], df["close"], df["volume"], 20)
    f["T3"] = (t3(df["close"], 5) / df["close"] - 1) * 100
    f["EWO"] = ewo(df["close"], 5, 35) / df["close"] * 100
    f["Low_5"] = (df["low"].rolling(5).min() / df["close"] - 1) * 100
    f["Safe_dump_50"] = df["high"].pct_change(50) * 100
    f["Weighted_price"] = (vwap(df["close"], df["volume"]) / df["close"] - 1) * 100

    # Additional indicators for improved class separability
    bb_pctb, bb_bw = bollinger_bands(df["close"], 20, 2)
    f["BB_pctB"] = bb_pctb
    f["BB_bandwidth"] = bb_bw
    macd_line, macd_signal, macd_hist = macd(df["close"], 12, 26, 9)
    f["MACD"] = macd_line
    f["MACD_signal"] = macd_signal
    f["MACD_hist"] = macd_hist
    f["ATR"] = atr(df["high"], df["low"], df["close"], 14)
    stoch_k, stoch_d = stochastic(df["high"], df["low"], df["close"], 14, 3)
    f["Stoch_K"] = stoch_k
    f["Stoch_D"] = stoch_d
    f["OBV_pct"] = obv_pct(df["close"], df["volume"], 20)

    return f


def add_lagged_features(features, lags):
    """
    Create lagged copies of all features.

    Parameters
    ----------
    features : pd.DataFrame
        Base feature DataFrame.
    lags : list of int
        Lag values in minutes (e.g., [1] or [1, 2, 3]).

    Returns
    -------
    combined : pd.DataFrame
        Original features + lagged features.
    """
    parts = [features]
    for lag in lags:
        lagged = features.shift(lag)
        lagged.columns = [f"{col}_lag{lag}" for col in features.columns]
        parts.append(lagged)
    return pd.concat(parts, axis=1)


def create_labels(df, label_type="direction"):
    """
    Create labels for prediction.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'close' column.
    label_type : str
        "direction" for binary (0=decrease, 1=increase) or
        "magnitude" for 10-class magnitude intervals.

    Returns
    -------
    labels : pd.Series
        Label series aligned with df index.
    """
    next_close = df["close"].shift(-1)
    change = next_close - df["close"]

    if label_type == "direction":
        return (change > 0).astype(int)

    elif label_type == "magnitude":
        pct_change = change / df["close"]

        # Compute thresholds: mean of positive and negative changes
        pos = pct_change[pct_change > 0]
        neg = pct_change[pct_change < 0]
        pos_mean = pos.mean() if len(pos) > 0 else 0.001
        neg_mean = neg.mean() if len(neg) > 0 else -0.001

        # Create 10 bins: class 0 and 9 for extremes outside mean thresholds
        # Paper: "mean of positive/negative changes define upper/lower-class thresholds"
        bins = np.linspace(neg_mean, pos_mean, 9)
        # Clip classes to 0-9
        labels = np.digitize(pct_change, bins)
        labels = np.clip(labels, 0, 9)
        return pd.Series(labels, index=df.index, name="magnitude")

    else:
        raise ValueError(f"Unknown label_type: {label_type}")


def prepare_dataset(df, lags_bilstm=(1,), lags_cnn=(1, 2, 3)):
    """
    Full pipeline: compute features, add lags, create labels, drop NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data from Binance.
    lags_bilstm : tuple
        Lag values for BiLSTM model (default: 1 minute).
    lags_cnn : tuple
        Lag values for CNN model (default: 1, 2, 3 minutes).

    Returns
    -------
    bilstm_data : dict with keys 'X', 'y' (direction labels)
    cnn_data : dict with keys 'X', 'y' (magnitude labels)
    index : pd.DatetimeIndex for alignment
    """
    base_features = compute_features(df)
    n_base = base_features.shape[1]
    print(f"Base features: {n_base}")

    # BiLSTM: base + 1-minute lag
    bilstm_features = add_lagged_features(base_features, list(lags_bilstm))
    # CNN: base + 1,2,3-minute lags
    cnn_features = add_lagged_features(base_features, list(lags_cnn))

    # Labels
    direction_labels = create_labels(df, "direction")
    magnitude_labels = create_labels(df, "magnitude")

    # Combine all to drop NaN rows consistently
    combined_idx = (
        bilstm_features.dropna().index
        .intersection(cnn_features.dropna().index)
        .intersection(direction_labels.dropna().index)
        .intersection(magnitude_labels.dropna().index)
    )

    bilstm_X = bilstm_features.loc[combined_idx].values
    cnn_X = cnn_features.loc[combined_idx].values
    dir_y = direction_labels.loc[combined_idx].values
    mag_y = magnitude_labels.loc[combined_idx].values

    print(f"BiLSTM features: {bilstm_X.shape[1]} "
          f"({n_base} base + {bilstm_X.shape[1] - n_base} lagged)")
    print(f"CNN features: {cnn_X.shape[1]} "
          f"({n_base} base + {cnn_X.shape[1] - n_base} lagged)")
    print(f"Samples: {len(combined_idx):,}")

    return (
        {"X": bilstm_X, "y": dir_y},
        {"X": cnn_X, "y": mag_y},
        combined_idx,
    )
