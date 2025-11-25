!pip install prophet shap
!pip install pystan==2.19.1.1
!pip install prophet
!pip install shap

import sys
import subprocess
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import shap
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pmdarima import auto_arima

# --- Initial Setup ---
print("Setting up environment: installing Optuna, SHAP, and pmdarima...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna", "shap", "pmdarima", "-q"])
warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Setup complete. Using device: {device}\n")

# 1. Generate Complex Multivariate Time Series
print("[STEP 1] Generating and preparing complex time series data...")

def generate_complex_data(n_steps=2000):
    t = np.arange(n_steps)
    
    # Non-linear trend and multi-seasonality
    trend = 100 + 0.05 * t + 0.0001 * t**2
    seasonal_yearly = 20 * np.sin(2 * np.pi * t / 365)
    seasonal_weekly = 5 * np.sin(2 * np.pi * t / 7)
    
    # Heteroskedasticity (Volatility clusters)
    volatility_regime = np.ones(n_steps)
    volatility_regime[500:800] = 3.0
    volatility_regime[1500:1700] = 2.5
    noise = np.random.normal(0, 1.5, n_steps) * volatility_regime

    price = trend + seasonal_yearly + seasonal_weekly + noise

    # Engineered Features
    volume = 1000 + (np.abs(noise) * 100) + np.random.normal(0, 50, n_steps)
    momentum = pd.Series(price).diff(7).fillna(0).values
    ma_50 = pd.Series(price).rolling(50).mean().fillna(method='bfill').values
    ma_divergence = price - ma_50

    df = pd.DataFrame({'price': price, 'volume': volume, 'momentum': momentum, 'ma_divergence': ma_divergence})
    return df

df = generate_complex_data()
features = ['price', 'volume', 'momentum', 'ma_divergence']
target = 'price'

plt.figure(figsize=(12, 4))
plt.plot(df['price'])
plt.title("Generated Complex Time Series (Price)")
plt.grid(True, alpha=0.3)
plt.show()

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

# Data Split (70/15/15)
n = len(df)
train_end = int(n * 0.7)
val_end = int(n * 0.85)
train_data = data_scaled[:train_end]
val_data = data_scaled[train_end:val_end]
test_data = data_scaled[val_end:]

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_len=30, horizon=5, target_col_idx=0):
        self.data = torch.FloatTensor(data)
        self.seq_len = seq_len
        self.horizon = horizon
        self.target_idx = target_col_idx

    def __len__(self):
        return len(self.data) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.horizon, self.target_idx]
        return x, y

# 2. Hyperparameter Tuning (Optuna)
print("\n[STEP 2] Optimizing LSTM Hyperparameters via Optuna (running 10 trials)...")

def objective(trial):
    hidden_dim = trial.suggest_categorical('hidden_dim', [32, 64, 128])
    num_layers = trial.suggest_int('num_layers', 1, 2)
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    model = nn.LSTM(len(features), hidden_dim, num_layers, batch_first=True, 
                    dropout=dropout if num_layers > 1 else 0).to(device)
    head = nn.Linear(hidden_dim, 5).to(device) 
    optimizer = optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)
    criterion = nn.MSELoss()

    train_ds = TimeSeriesDataset(train_data, seq_len=30)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    
    model.train()
    for _ in range(5):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out, _ = model(x)
            preds = head(out[:, -1, :])
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
    return loss.item()

study = optuna.create_study(direction='minimize')
optuna.logging.set_verbosity(optuna.logging.WARNING)
study.optimize(objective, n_trials=10)
best_params = study.best_params
print(f"Optimal Parameters Found: {best_params}")

# 3. Final Model Training
print("\n[STEP 3] Training final production LSTM model with Early Stopping...")

class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, 
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMForecaster(input_dim=len(features),
                       hidden_dim=best_params['hidden_dim'],
                       num_layers=best_params['num_layers'],
                       dropout=best_params['dropout'],
                       horizon=5).to(device)

optimizer = optim.Adam(model.parameters(), lr=best_params['lr'])
criterion = nn.MSELoss()

SEQ_LEN = 30
train_loader = DataLoader(TimeSeriesDataset(train_data, seq_len=SEQ_LEN), batch_size=32, shuffle=True)
val_loader = DataLoader(TimeSeriesDataset(val_data, seq_len=SEQ_LEN), batch_size=32)
test_loader = DataLoader(TimeSeriesDataset(test_data, seq_len=SEQ_LEN), batch_size=32, shuffle=False)

patience = 5
min_val_loss = float('inf')
counter = 0

for epoch in range(50):
    model.train()
    batch_losses = []
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    train_loss = np.mean(batch_losses)

    model.eval()
    val_batch_losses = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            val_batch_losses.append(criterion(preds, y).item())
    val_loss = np.mean(val_batch_losses)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")

    if val_loss < min_val_loss:
        min_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        counter += 1
        if counter >= patience:
            print(f"Early Stopping triggered at Epoch {epoch}.")
            break

model.load_state_dict(torch.load('best_model.pth'))

# 4. Evaluation and Baseline Comparison
print("\n[STEP 4] Evaluating model and running SARIMAX baseline...")

def inverse_transform_data(data_scaled, scaler, feature_index=0):
    dummy = np.zeros((len(data_scaled), scaler.n_features_in_))
    dummy[:, feature_index] = data_scaled.flatten()
    return scaler.inverse_transform(dummy)[:, feature_index]

# LSTM Predictions
model.eval()
all_preds, all_actuals = [], []
with torch.no_grad():
    for x, y in test_loader:
        preds_scaled = model(x.to(device)).cpu().numpy()
        all_preds.extend(preds_scaled[:, 0])
        all_actuals.extend(y.cpu().numpy()[:, 0])

inv_pred = inverse_transform_data(np.array(all_preds).reshape(-1, 1), scaler, 0)
inv_actual = inverse_transform_data(np.array(all_actuals).reshape(-1, 1), scaler, 0)

# SARIMAX Baseline
univariate_train = df['price'][:train_end]
arima_model = auto_arima(univariate_train, seasonal=True, m=7, suppress_warnings=True, stepwise=True)
sarimax_forecast = arima_model.predict(n_periods=len(inv_actual))

# Metrics
rmse_lstm = np.sqrt(mean_squared_error(inv_actual, inv_pred))
mae_lstm = mean_absolute_error(inv_actual, inv_pred)
mape_lstm = np.mean(np.abs((inv_actual - inv_pred) / inv_actual)) * 100

rmse_sarimax = np.sqrt(mean_squared_error(inv_actual, sarimax_forecast))
mae_sarimax = mean_absolute_error(inv_actual, sarimax_forecast)

print("\n--- Performance Metrics (Test Set) ---")
print(f"LSTM RMSE: {rmse_lstm:.2f}")
print(f"SARIMAX RMSE (Baseline): {rmse_sarimax:.2f}")
print(f"LSTM MAE: {mae_lstm:.2f}")
print(f"LSTM MAPE: {mape_lstm:.2f}%")
print(f"LSTM Improvement (RMSE): {((rmse_sarimax - rmse_lstm) / rmse_sarimax * 100):.2f}%")
print("--------------------------------------")

# 5. Explainability (SHAP)
print("\n[STEP 5] Generating SHAP explanations for model interpretability...")

bg_loader = DataLoader(TimeSeriesDataset(train_data, seq_len=SEQ_LEN), batch_size=100, shuffle=True)
bg_data, _ = next(iter(bg_loader))
bg_data = bg_data.to(device)

explainer = shap.GradientExplainer(model, bg_data)

test_sample_loader = DataLoader(TimeSeriesDataset(test_data, seq_len=SEQ_LEN), batch_size=10, shuffle=False)
test_sample, _ = next(iter(test_sample_loader))
test_sample = test_sample.to(device)

print("Calculating SHAP feature contributions (this may take a moment)...")
shap_values = explainer.shap_values(test_sample)

# --- SHAP Visualizations ---

# A. Global Feature Importance (Which input feature matters most?)
feature_importance = np.abs(shap_values).mean(axis=(0, 1, 3)) 

plt.figure(figsize=(10, 5))
sns.barplot(x=features, y=feature_importance, palette='viridis')
plt.title("Global Feature Importance (SHAP)")
plt.ylabel("Mean |SHAP Value|")
plt.grid(True, alpha=0.3)
plt.show()

# B. Temporal Importance (Which lag/day in the past matters most?)
time_importance = np.abs(shap_values).mean(axis=(0, 2, 3)) 

plt.figure(figsize=(10, 4))
plt.plot(range(SEQ_LEN), time_importance, marker='o', color='#d62728')
plt.title("Temporal Importance: Recency Bias Analysis")
plt.xlabel(f"Lag (Days in the past, 0 is oldest, {SEQ_LEN-1} is yesterday)")
plt.ylabel("Average Impact on Forecast")
plt.grid(True, alpha=0.3)
plt.show()

# C. Actual vs Forecast Plot (First 100 steps)
plt.figure(figsize=(12, 5))
plt.plot(inv_actual[:100], label='Actual Price', color='black', alpha=0.7)
plt.plot(inv_pred[:100], label='LSTM Forecast', color='#1f77b4', linewidth=2)
plt.title("LSTM Forecast vs Actual Price (Test Set)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("\nProject analysis and visualizations complete.")