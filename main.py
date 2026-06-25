import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Input, Model
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

def main():
    print("====================================================")
    print("Project 53: Air Quality Prediction using LSTM")
    print("Goal: Predict next-hour AQI from pollutant concentrations")
    print("====================================================\n")

    np.random.seed(42)
    tf.random.set_seed(42)

    # ------------------------------------------------------------------ #
    # 1. Synthetic Air Quality Dataset — 8760 hourly steps (1 year)
    # ------------------------------------------------------------------ #
    num_hours = 8760
    t = np.arange(num_hours, dtype=np.float32)

    hour_of_day = t % 24
    day_of_week = (t // 24) % 7

    # Rush-hour traffic profile (morning 8am + evening 5pm peaks)
    morning = np.exp(-0.5 * ((hour_of_day - 8)  / 1.5) ** 2)
    evening = np.exp(-0.5 * ((hour_of_day - 17) / 1.5) ** 2)
    rush    = (morning + evening) * np.where(day_of_week < 5, 1.0, 0.4)

    # Annual seasonality (worse in winter)
    seasonal = 1.0 + 0.4 * np.cos(2 * np.pi * t / 8760 + np.pi)  # peaks in winter

    # --- PM2.5 (µg/m3): rush-hour peaks + seasonal + noise ---
    pm25 = 20.0 + 80.0 * rush * seasonal + np.random.normal(0, 6, num_hours)
    pm25 = np.clip(pm25, 5.0, 250.0)

    # --- NO2 (µg/m3): correlated with traffic ---
    no2 = 15.0 + 60.0 * rush * seasonal + np.random.normal(0, 5, num_hours)
    no2 = np.clip(no2, 10.0, 200.0)

    # --- CO (mg/m3): daily combustion cycle ---
    co = 0.5 + 3.0 * rush * seasonal + np.random.normal(0, 0.2, num_hours)
    co = np.clip(co, 0.2, 10.0)

    # --- Temperature (deg C): annual + daily sinusoid ---
    annual_cycle = 15.0 * np.sin(2 * np.pi * t / 8760 - np.pi / 2)
    daily_cycle  = 5.0  * np.sin(2 * np.pi * t / 24   - np.pi / 2)
    temperature  = 15.0 + annual_cycle + daily_cycle + np.random.normal(0, 1.5, num_hours)

    # --- Humidity (%): inversely correlated with temperature ---
    humidity = 70.0 - 0.6 * temperature + np.random.normal(0, 5, num_hours)
    humidity = np.clip(humidity, 20.0, 95.0)

    # --- AQI: derived from PM2.5 (dominant), NO2, CO contributions ---
    aqi = (0.6 * pm25 + 0.25 * no2 * 0.5 + 0.15 * co * 10.0
           + np.random.normal(0, 4, num_hours))
    aqi = np.clip(aqi, 0.0, 300.0)

    # Stack features: (8760, 5)
    data = np.stack([pm25, no2, co, temperature, humidity], axis=1)
    feature_names = ['PM2.5', 'NO2', 'CO', 'Temperature', 'Humidity']

    print(f"Synthetic dataset: {data.shape} — features: {feature_names}")
    print(f"  AQI: min={aqi.min():.1f}, max={aqi.max():.1f}, mean={aqi.mean():.1f}\n")

    # ------------------------------------------------------------------ #
    # 2. Train / Validation / Test Split  (70% / 15% / 15%)
    # ------------------------------------------------------------------ #
    n = len(data)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)

    train_feats = data[:train_end];   train_aqi = aqi[:train_end]
    val_feats   = data[train_end:val_end]; val_aqi = aqi[train_end:val_end]
    test_feats  = data[val_end:];    test_aqi  = aqi[val_end:]

    print(f"Splits: Train={len(train_feats)}h, Val={len(val_feats)}h, Test={len(test_feats)}h\n")

    # ------------------------------------------------------------------ #
    # 3. Z-Score Standardization
    # ------------------------------------------------------------------ #
    feat_mean = train_feats.mean(axis=0)
    feat_std  = train_feats.std(axis=0)
    feat_std  = np.where(feat_std == 0, 1.0, feat_std)

    aqi_mean = train_aqi.mean()
    aqi_std  = train_aqi.std()

    train_feats_sc = (train_feats - feat_mean) / feat_std
    val_feats_sc   = (val_feats   - feat_mean) / feat_std
    test_feats_sc  = (test_feats  - feat_mean) / feat_std

    train_aqi_sc = (train_aqi - aqi_mean) / aqi_std
    val_aqi_sc   = (val_aqi   - aqi_mean) / aqi_std
    test_aqi_sc  = (test_aqi  - aqi_mean) / aqi_std

    # ------------------------------------------------------------------ #
    # 4. Sliding Window Sequences (lookback=24h)
    # ------------------------------------------------------------------ #
    LOOKBACK = 24

    def make_sequences(feats_sc, aqi_sc, lookback=24):
        X, y = [], []
        for i in range(len(feats_sc) - lookback):
            X.append(feats_sc[i : i + lookback])
            y.append(aqi_sc[i + lookback])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_train, y_train = make_sequences(train_feats_sc, train_aqi_sc)
    X_val,   y_val   = make_sequences(val_feats_sc,   val_aqi_sc)
    X_test,  y_test  = make_sequences(test_feats_sc,  test_aqi_sc)

    print(f"Sequences (lookback={LOOKBACK}h):")
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}  y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}  y_test:  {y_test.shape}\n")

    # ------------------------------------------------------------------ #
    # 5. Stacked LSTM Model
    # ------------------------------------------------------------------ #
    inp = Input(shape=(LOOKBACK, X_train.shape[-1]), name='input')
    x   = layers.LSTM(128, activation='tanh', return_sequences=True, name='lstm_1')(inp)
    x   = layers.Dropout(0.2, name='dropout')(x)
    x   = layers.LSTM(64,  activation='tanh', return_sequences=False, name='lstm_2')(x)
    x   = layers.Dense(32, activation='relu', name='dense_1')(x)
    out = layers.Dense(1, name='output')(x)

    model = Model(inp, out, name='AQI_LSTM')
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
    model.summary()

    # ------------------------------------------------------------------ #
    # 6. Training
    # ------------------------------------------------------------------ #
    EPOCHS     = 20
    BATCH_SIZE = 64

    print(f"\nTraining LSTM (epochs={EPOCHS}, batch={BATCH_SIZE})...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        shuffle=True,
        verbose=1
    )

    # ------------------------------------------------------------------ #
    # 7. Evaluation — de-standardize to raw AQI
    # ------------------------------------------------------------------ #
    pred_sc   = model.predict(X_test, verbose=0).flatten()
    pred_aqi  = pred_sc  * aqi_std + aqi_mean
    true_aqi  = y_test   * aqi_std + aqi_mean
    pred_aqi  = np.clip(pred_aqi, 0.0, 500.0)

    mae  = np.mean(np.abs(pred_aqi - true_aqi))
    rmse = np.sqrt(np.mean((pred_aqi - true_aqi) ** 2))

    print(f"\nTest Set Evaluation:")
    print(f"  MAE  : {mae:.2f} AQI units")
    print(f"  RMSE : {rmse:.2f} AQI units\n")

    # ------------------------------------------------------------------ #
    # 8. AQI Category Helper
    # ------------------------------------------------------------------ #
    def aqi_category(val):
        if val <= 50:   return 'Good',          '#2ecc71'
        if val <= 100:  return 'Moderate',       '#f1c40f'
        if val <= 150:  return 'Unhealthy-SG',   '#e67e22'
        if val <= 200:  return 'Unhealthy',      '#e74c3c'
        if val <= 300:  return 'Very Unhealthy', '#9b59b6'
        return 'Hazardous', '#7f0000'

    # ------------------------------------------------------------------ #
    # 9. 3-Panel Dashboard
    # ------------------------------------------------------------------ #
    print("Generating 3-panel AQI forecasting dashboard...")

    ZOOM  = 168  # 1-week zoom
    zoom_t = np.arange(ZOOM)

    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 1, hspace=0.50)

    # ── Panel 1: Training & Validation Loss ────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(history.history['loss'],     label='Training Loss',   color='#e74c3c', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', color='#3498db', linewidth=2)
    ax1.set_title("LSTM Training Loss (MSE)", fontsize=12, fontweight='bold', pad=8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss")
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.35)

    # ── Panel 2: Full Test AQI Forecast ────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(true_aqi, label='True AQI',      color='#2c3e50', linewidth=1.0, alpha=0.85)
    ax2.plot(pred_aqi, label='LSTM Forecast', color='#e67e22', linewidth=1.0,
             linestyle='--', alpha=0.90)

    # AQI threshold bands
    band_defs = [(0,50,'#2ecc71',0.08), (50,100,'#f1c40f',0.08),
                 (100,150,'#e67e22',0.08), (150,200,'#e74c3c',0.08),
                 (200,300,'#9b59b6',0.08)]
    for lo, hi, col, alpha in band_defs:
        ax2.axhspan(lo, hi, color=col, alpha=alpha)

    ax2.set_title("AQI Forecast — Full Test Period", fontsize=12, fontweight='bold', pad=8)
    ax2.set_xlabel("Hours in Test Set")
    ax2.set_ylabel("Air Quality Index (AQI)")
    metric_txt = f"MAE: {mae:.1f}  |  RMSE: {rmse:.1f} AQI units"
    ax2.text(0.02, 0.93, metric_txt, transform=ax2.transAxes, fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f8f9fa', alpha=0.85, edgecolor='#ccc'))
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.25)

    # ── Panel 3: 1-Week Zoom + AQI Category Coloring ───────────────────
    ax3 = fig.add_subplot(gs[2])
    for i in range(ZOOM - 1):
        cat, col = aqi_category(true_aqi[i])
        ax3.fill_between([i, i+1], true_aqi[i], true_aqi[i+1],
                         color=col, alpha=0.18)

    ax3.plot(zoom_t, true_aqi[:ZOOM], label='True AQI',      color='#2c3e50', linewidth=1.8)
    ax3.plot(zoom_t, pred_aqi[:ZOOM], label='LSTM Forecast', color='#e74c3c', linewidth=1.8,
             linestyle='--')

    # Category legend
    cat_patches = [
        mpatches.Patch(color='#2ecc71', label='Good (0-50)'),
        mpatches.Patch(color='#f1c40f', label='Moderate (51-100)'),
        mpatches.Patch(color='#e67e22', label='Unhealthy-SG (101-150)'),
        mpatches.Patch(color='#e74c3c', label='Unhealthy (151-200)'),
        mpatches.Patch(color='#9b59b6', label='Very Unhealthy (201-300)'),
    ]
    ax3.set_title("AQI Forecast — 1-Week Zoom with Category Bands", fontsize=12, fontweight='bold', pad=8)
    ax3.set_xlabel("Hour of Week")
    ax3.set_ylabel("Air Quality Index (AQI)")
    day_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    ax3.set_xticks([d * 24 + 12 for d in range(7)])
    ax3.set_xticklabels(day_labels)
    ax3.legend(handles=[ax3.lines[0], ax3.lines[1]] + cat_patches,
               loc='upper right', fontsize=8, ncol=2)
    ax3.grid(True, linestyle='--', alpha=0.25)

    fig.suptitle("Project 53: Air Quality Prediction using Stacked LSTM",
                 fontsize=14, fontweight='bold', y=1.01)

    output_filename = "aqi_prediction_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"Success! Dashboard saved as '{output_filename}'.")
    print("====================================================")


if __name__ == "__main__":
    main()
