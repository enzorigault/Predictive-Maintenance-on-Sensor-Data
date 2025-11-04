import numpy as np
import pandas as pd
import h5py

n_samples = 100000
np.random.seed(42)

timestamps = pd.date_range("2023-01-01", periods=n_samples, freq="min")
temperature = 70 + 10 * np.random.randn(n_samples)
vibration = 0.5 + 0.3 * np.random.randn(n_samples)
voltage = 220 + 5 * np.random.randn(n_samples)
failures = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])  # Rare failures

with h5py.File("predictive_maintenance.h5", "w") as f:
    f.create_dataset("timestamp", data=np.array(timestamps.astype('S')))
    f.create_dataset("temperature", data=temperature)
    f.create_dataset("vibration", data=vibration)
    f.create_dataset("voltage", data=voltage)
    f.create_dataset("failure", data=failures)
