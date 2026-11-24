# DATA CARD: ESPset

## Source & Identification
- **Title**: ESPset: A vibration dataset for Electrical Submersible Pumps fault diagnosis and anomaly detection
- **Authors**: Pellegrini et al., 2024
- **Repository**: Mendeley Data, Version 3
- **DOI**: [10.17632/m268jsw339.3](https://doi.org/10.17632/m268jsw339.3)
- **License**: CC BY 4.0

## Files
1. `features.csv`: 6,032 samples x 10 columns (';'-delimited)
   - `id`: Row index (0 to 6031)
   - `esp_id`: Pump identifier (11 discrete physical pumps, 0 to 10)
   - `label`: Operating condition / fault class (5 classes: Normal, Unbalance, Faulty sensor, Rubbing, Misalignment)
   - `median(8,13)`: Median vibration acceleration spectral amplitude in the 8-13 Hz band
   - `rms(98,102)`: RMS spectral amplitude in the 98-102 Hz band
   - `median(98,102)`: Median vibration acceleration spectral amplitude in the 98-102 Hz band
   - `peak1x`: Peak vibration amplitude at the 1X rotational frequency
   - `peak2x`: Peak vibration amplitude at the 2X harmonic frequency
   - `a`: Linear trend slope parameter of log-spectrum envelope
   - `b`: Linear trend intercept parameter of log-spectrum envelope
2. `spectrum.csv`: Raw ASCII FFT spectra (~1.8 GB).
3. `spectrum.npy`: Memory-mapped binary float32 array (6,032 x 12,103 order-normalized FFT bins).
   - Frequency resolution / mapping: Order-normalized where 1X rotational harmonic = bin 3003, 2X harmonic = bin 6006.

## Class Distribution & Severity
| Class Name | Count | Percentage | Imbalance vs Normal |
| :--- | :--- | :--- | :--- |
| Normal | 4,801 | 79.59% | 1.0 : 1 |
| Unbalance | 576 | 9.55% | 8.33 : 1 |
| Faulty sensor | 295 | 4.89% | 16.27 : 1 |
| Rubbing | 290 | 4.81% | 16.56 : 1 |
| Misalignment | 70 | 1.16% | 68.59 : 1 |
| **Total** | **6,032** | **100.0%** | **Max Imbalance: 68.59 : 1** |

## Critical Industrial & Machine Learning Properties
1. **Severe Imbalance**: Misalignment has only 70 total instances in the entire dataset. In class-incremental scenarios where it arrives in late stages, few-shot representation retention is vital.
2. **Multi-Unit Variation (Domain Shift)**: The data comes from 11 distinct physical ESP pumps (`esp_id` 0 to 10). Operating speeds, loads, and sensor baselines vary significantly across pumps.
3. **Data Leakage Vulnerability**: Standard random k-fold cross-validation mixes samples from the same pump across train and test partitions. Due to serial autocorrelation or pump-specific baseline shifts, random splits report deceptively high performance (leakage). Group-based splits (e.g. Leave-One-Pump-Out, GroupKFold) are required for true out-of-domain evaluation.
4. **Spectral Characteristics**: Order-normalized FFT bins align rotational harmonics (1X at bin 3003, 2X at bin 6006). Unbalance primarily elevates 1X, while Misalignment elevates both 1X and 2X harmonics.
