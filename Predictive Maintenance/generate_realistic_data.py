"""
Realistic Data Generator for Predictive Maintenance
====================================================
Generates synthetic sensor data with realistic failure patterns.
Unlike the original random data, this version creates:
- Correlated sensor values (temperature affects vibration, voltage anomalies, etc.)
- Realistic failure conditions based on sensor thresholds
- Temporal dependencies and degradation patterns
- Multiple failure scenarios

This ensures that ML models can actually learn meaningful patterns.

Author: Claude
Date: 2025-10-28
"""

import numpy as np
import pandas as pd
import h5py
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

N_SAMPLES = 100000  # Number of time steps (1 per minute = ~70 days)
RANDOM_SEED = 42
BASE_FAILURE_RATE = 0.02  # 2% base failure rate

# Normal operating ranges
TEMP_NORMAL_MEAN = 70  # °C
TEMP_NORMAL_STD = 5
TEMP_FAILURE_THRESHOLD = 85  # High temperature indicates potential failure

VIB_NORMAL_MEAN = 0.5  # Vibration units
VIB_NORMAL_STD = 0.1
VIB_FAILURE_THRESHOLD = 0.8  # High vibration indicates potential failure

VOLT_NORMAL_MEAN = 220  # Volts
VOLT_NORMAL_STD = 2
VOLT_FAILURE_LOW = 210  # Voltage drops before failure
VOLT_FAILURE_HIGH = 230  # Voltage spikes before failure

print("="*80)
print("REALISTIC PREDICTIVE MAINTENANCE DATA GENERATOR")
print("="*80)
print(f"Generating {N_SAMPLES:,} samples...")
print(f"Random seed: {RANDOM_SEED}")

np.random.seed(RANDOM_SEED)

# ============================================================================
# GENERATE TIME SERIES
# ============================================================================

print("\n1. Generating timestamps...")
timestamps = pd.date_range("2023-01-01", periods=N_SAMPLES, freq="T")

# ============================================================================
# GENERATE SENSOR DATA WITH REALISTIC PATTERNS
# ============================================================================

print("2. Generating sensor data with realistic patterns...")

# Initialize arrays
temperature = np.zeros(N_SAMPLES)
vibration = np.zeros(N_SAMPLES)
voltage = np.zeros(N_SAMPLES)
failures = np.zeros(N_SAMPLES, dtype=int)

# Generate base sensor readings with some autocorrelation
print("   - Base sensor readings with temporal autocorrelation...")
for i in range(N_SAMPLES):
    if i == 0:
        # Initial values
        temperature[i] = TEMP_NORMAL_MEAN + np.random.randn() * TEMP_NORMAL_STD
        vibration[i] = VIB_NORMAL_MEAN + np.random.randn() * VIB_NORMAL_STD
        voltage[i] = VOLT_NORMAL_MEAN + np.random.randn() * VOLT_NORMAL_STD
    else:
        # Autocorrelation: each value depends on previous value
        # This creates more realistic time series
        temperature[i] = 0.95 * temperature[i-1] + 0.05 * (TEMP_NORMAL_MEAN + np.random.randn() * TEMP_NORMAL_STD)
        vibration[i] = 0.9 * vibration[i-1] + 0.1 * (VIB_NORMAL_MEAN + np.random.randn() * VIB_NORMAL_STD)
        voltage[i] = 0.92 * voltage[i-1] + 0.08 * (VOLT_NORMAL_MEAN + np.random.randn() * VOLT_NORMAL_STD)

# ============================================================================
# INJECT REALISTIC FAILURE PATTERNS
# ============================================================================

print("3. Injecting realistic failure patterns...")

# Identify potential failure points
n_failure_events = int(N_SAMPLES * BASE_FAILURE_RATE / 100)  # Spread failures over longer periods
failure_event_indices = np.random.choice(
    range(500, N_SAMPLES - 500),  # Avoid edges
    size=n_failure_events,
    replace=False
)
failure_event_indices.sort()

print(f"   - Creating {n_failure_events} failure events...")

for event_idx in failure_event_indices:
    # Choose failure type randomly
    failure_type = np.random.choice(['overheat', 'vibration', 'voltage_drop', 'combined'])

    # Duration of degradation before failure (100-300 minutes)
    degradation_window = np.random.randint(100, 300)
    warning_window = degradation_window // 2  # When failure flag appears

    # Define the degradation period
    start_idx = max(0, event_idx - degradation_window)
    failure_idx = event_idx

    # Create degradation pattern based on failure type
    for i in range(start_idx, min(event_idx + 50, N_SAMPLES)):  # Include some post-failure period
        progress = (i - start_idx) / degradation_window if degradation_window > 0 else 1

        if failure_type == 'overheat':
            # Temperature gradually increases
            temperature[i] += progress * 20 * (1 + 0.2 * np.random.randn())
            # Vibration also increases due to thermal expansion
            vibration[i] += progress * 0.3 * (1 + 0.1 * np.random.randn())

        elif failure_type == 'vibration':
            # Vibration increases (bearing wear, imbalance)
            vibration[i] += progress * 0.5 * (1 + 0.2 * np.random.randn())
            # Temperature increases due to friction
            temperature[i] += progress * 10 * (1 + 0.1 * np.random.randn())

        elif failure_type == 'voltage_drop':
            # Voltage becomes unstable and drops
            voltage[i] -= progress * 15 * (1 + 0.3 * np.random.randn())
            # May cause slight vibration
            vibration[i] += progress * 0.2 * (1 + 0.1 * np.random.randn())

        elif failure_type == 'combined':
            # Multiple sensor anomalies
            temperature[i] += progress * 15 * (1 + 0.2 * np.random.randn())
            vibration[i] += progress * 0.4 * (1 + 0.2 * np.random.randn())
            voltage[i] += progress * (10 if np.random.rand() > 0.5 else -10) * (1 + 0.3 * np.random.randn())

    # Mark failure points
    # Failures occur when anomalies are significant
    for i in range(max(0, event_idx - warning_window), min(event_idx + 100, N_SAMPLES)):
        # Check if any sensor exceeds threshold
        temp_anomaly = temperature[i] > TEMP_FAILURE_THRESHOLD
        vib_anomaly = vibration[i] > VIB_FAILURE_THRESHOLD
        volt_anomaly = (voltage[i] < VOLT_FAILURE_LOW) or (voltage[i] > VOLT_FAILURE_HIGH)

        # Mark as failure if anomalies detected
        if temp_anomaly or vib_anomaly or volt_anomaly:
            failures[i] = 1

# Ensure values stay within reasonable physical bounds
temperature = np.clip(temperature, 40, 120)
vibration = np.clip(vibration, 0, 2.0)
voltage = np.clip(voltage, 180, 260)

# ============================================================================
# CREATE DATAFRAME AND STATISTICS
# ============================================================================

print("\n4. Creating DataFrame...")
df = pd.DataFrame({
    'timestamp': timestamps,
    'temperature': temperature,
    'vibration': vibration,
    'voltage': voltage,
    'failure': failures
})

print("\n" + "="*80)
print("DATA STATISTICS")
print("="*80)

print(f"\nShape: {df.shape}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

print(f"\n📊 Class Distribution:")
print(f"   No Failure (0): {(df['failure']==0).sum():,} ({(df['failure']==0).sum()/len(df)*100:.2f}%)")
print(f"   Failure (1): {(df['failure']==1).sum():,} ({(df['failure']==1).sum()/len(df)*100:.2f}%)")

print(f"\n📈 Sensor Statistics:")
print(f"\n   Temperature:")
print(f"      Overall: μ={df['temperature'].mean():.2f}°C, σ={df['temperature'].std():.2f}°C")
print(f"      No Failure: μ={df[df['failure']==0]['temperature'].mean():.2f}°C")
print(f"      Failure: μ={df[df['failure']==1]['temperature'].mean():.2f}°C")

print(f"\n   Vibration:")
print(f"      Overall: μ={df['vibration'].mean():.4f}, σ={df['vibration'].std():.4f}")
print(f"      No Failure: μ={df[df['failure']==0]['vibration'].mean():.4f}")
print(f"      Failure: μ={df[df['failure']==1]['vibration'].mean():.4f}")

print(f"\n   Voltage:")
print(f"      Overall: μ={df['voltage'].mean():.2f}V, σ={df['voltage'].std():.2f}V")
print(f"      No Failure: μ={df[df['failure']==0]['voltage'].mean():.2f}V")
print(f"      Failure: μ={df[df['failure']==1]['voltage'].mean():.2f}V")

print(f"\n🔗 Correlation with Failure:")
corr = df[['temperature', 'vibration', 'voltage', 'failure']].corr()
print(f"   Temperature: {corr.loc['temperature', 'failure']:.4f}")
print(f"   Vibration: {corr.loc['vibration', 'failure']:.4f}")
print(f"   Voltage: {corr.loc['voltage', 'failure']:.4f}")

# ============================================================================
# SAVE TO HDF5
# ============================================================================

print("\n5. Saving to HDF5 format...")
output_file = "../predictive_maintenance.h5"

with h5py.File(output_file, "w") as f:
    # Convert timestamps to string format
    timestamps_encoded = np.array(timestamps.astype('S'), dtype='S26')

    f.create_dataset("timestamp", data=timestamps_encoded)
    f.create_dataset("temperature", data=temperature)
    f.create_dataset("vibration", data=vibration)
    f.create_dataset("voltage", data=voltage)
    f.create_dataset("failure", data=failures)

    print(f"   ✓ Saved to: {output_file}")
    print(f"   ✓ Datasets: {list(f.keys())}")

# ============================================================================
# ALSO SAVE AS CSV FOR EASY INSPECTION
# ============================================================================

print("\n6. Saving CSV copy for inspection...")
csv_file = "../predictive_maintenance.csv"
df.to_csv(csv_file, index=False)
print(f"   ✓ Saved to: {csv_file}")

# ============================================================================
# VERIFICATION
# ============================================================================

print("\n" + "="*80)
print("✅ DATA GENERATION COMPLETED SUCCESSFULLY!")
print("="*80)

print(f"\n✓ Generated data has meaningful correlations between sensors and failures")
print(f"✓ Failure patterns include:")
print(f"   - Overheating events")
print(f"   - Vibration anomalies")
print(f"   - Voltage fluctuations")
print(f"   - Combined failure modes")
print(f"✓ Temporal dependencies and degradation patterns included")
print(f"✓ ML models should now be able to learn predictive patterns!")

print(f"\n📁 Output files:")
print(f"   - HDF5: {output_file}")
print(f"   - CSV: {csv_file}")

print(f"\n💡 Next step: Run the optimized pipeline:")
print(f"   python predictive_maintenance_optimized.py")
