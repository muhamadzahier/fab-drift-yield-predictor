# Fab Chamber Drift and Yield Predictor

![Fab Chamber Drift and Yield Predictor overview](assets/demo.gif)

Short demo: paint the sensor map and watch the prediction, score, and patch signal update.

Live Demo: https://muhamadzahier.github.io/fab-drift-yield-predictor/

A small sensor model for semiconductor fab chambers. It predicts pass or fail from tool sensor data and flags unusual behavior before wafer testing.

The model is called FabDriftMoE. It has 212,226 parameters and runs on CPU with a 0.409 MB static INT8 ONNX file.

## What This Solves

Wafer testing happens after processing. A chamber problem can affect many wafers before the next test result. This model uses process sensor data to estimate the pass or fail risk for each run. It also computes an anomaly score from latent distance and reconstruction error. The score can warn about chamber drift or an unseen fault before the wafer is tested.

This is virtual metrology and an early warning layer. It does not replace wafer inspection. It helps decide which runs need attention first.

## How It Connects to Wafer Inspection

| Step | What happens |
| :--- | :--- |
| 1 | The chamber sends sensor data for each run |
| 2 | This model predicts pass or fail and computes an anomaly score |
| 3 | A high risk run gets an early warning |
| 4 | Wafer inspection confirms the defect type and yield |
| 5 | The result feeds back to chamber maintenance |

The companion wafer inspection project is here:

https://github.com/muhamadzahier/wafer-detector

## Architecture

The model takes sensor tokens, not raw CSV rows. Each patch has 16 sensor values and 16 missing value mask values. The patch input is 32 values.

- Dynamic sensor patching supports 4 patches for AI4I and 30 patches for SECOM
- A 4x convolutional compressor reduces the patch count
- 1D RoPE lets the attention layer handle different patch counts
- RMSNorm is used before the attention and feed forward blocks
- SwiGLU feed forward layers
- Loss-free Sparse MoE with 1 shared expert and 4 routed experts, top 2 routing
- A pass or fail classifier head
- A reconstructor head for the anomaly score

| Item | Value |
| :--- | :--- |
| Parameters | 212,226 |
| FP32 weight memory | 829.0 KB |
| INT8 weight memory | 207.3 KB |
| Model dimension | 64 |
| Attention heads | 4 |
| Routed experts | 4 |
| Shared experts | 1 |
| Top k | 2 |
| Patch input | 16 sensor values plus 16 mask values |
| Compressor | 4x sequence reduction |
| Outputs | logits, latent, reconstruction error |

| Name | Shape | Meaning |
| :--- | :--- | :--- |
| sensor_tokens | batch, num_patches, 32 | Input sensor patches |
| logits | batch, 2 | Pass and fail logits |
| latent | batch, 64 | Latent vector for anomaly scoring |
| recon_err | batch | Reconstruction error |

![Encoder attention and MoE routing](assets/attention_moe.png)

## Datasets

| Dataset | Runs | Input channels | Pass | Fail | Hidden test |
| :--- | :--- | :--- | :--- | :--- | :--- |
| UCI SECOM | 1567 | 474 active sensors | 1463 | 104 | None |
| AI4I 2020 | 10000 | 14 engineered channels | 9661 | 339 | 98 hidden OSF |

The SECOM sensor count is after dropping constant columns. The AI4I channels are engineered from the raw tool telemetry.

The hidden OSF test removes all Overstrain Failure samples from training. The model never sees that fault class. Those 98 samples are used to test open-set anomaly detection.

| Split | SECOM | AI4I |
| :--- | :--- | :--- |
| Train | 1096 samples, 30 patches, 32 values | 6931 samples, 4 patches, 32 values |
| Val | 235 samples, 30 patches, 32 values | 1485 samples, 4 patches, 32 values |
| Test | 236 samples, 30 patches, 32 values | 1486 samples, 4 patches, 32 values |
| Hidden OSF | Not used | 98 samples, 4 patches, 32 values |

## Training

The notebook trains the model for 30 epochs with AdamW, a cosine learning rate schedule, label smoothing, and a reconstruction loss. The best validation macro F1 is 0.7456.

![Training and validation curves](assets/training_curves.png)

## Results

All numbers in this section come from the notebook output.

| Dataset | Format | Exact Match | Precision | Recall | Macro F1 | Size (MB) | Latency (ms) | Samples/sec |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AI4I | FP32 | 0.9791 | 0.7702 | 0.9216 | 0.8279 | 0.8704 | 0.4299 | 2326.2930 |
| AI4I | INT8 | 0.9771 | 0.7566 | 0.9206 | 0.8170 | 0.4088 | 0.5272 | 1896.7298 |
| SECOM | FP32 | 0.9110 | 0.5803 | 0.5466 | 0.5565 | 0.8704 | 0.4857 | 2058.8312 |
| SECOM | INT8 | 0.9195 | 0.6123 | 0.5511 | 0.5658 | 0.4088 | 0.6207 | 1610.9694 |

Static INT8 is 53.0% smaller than FP32. It is slightly slower on CPU. The accuracy is close on AI4I and slightly better on SECOM.

![Model size, latency, and macro F1](assets/benchmark.png)

## Open-Set Anomaly Detection

The model uses L2 normalized latent centroids for each machine family. The anomaly score is the nearest centroid distance plus 1.5 times the reconstruction error. The alert threshold is the 90th percentile of validation scores.

| Item | AI4I | SECOM |
| :--- | :--- | :--- |
| Alert threshold, 90th percentile | 0.782 | 0.677 |
| Known test mean score | 0.441 | Not printed |
| Hidden OSF mean score | 0.884 | Not applicable |
| Hidden OSF alert rate | 62.2% | Not applicable |

The 10 sample edge test below shows both correct alerts and misses.

| Sample | True | Pred | Score | Threshold | Alert |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | AI4I Pass | Pass | 0.447 | 0.78 | Normal |
| 02 | AI4I Pass | Pass | 0.202 | 0.78 | Normal |
| 03 | AI4I Fail | Fail | 0.503 | 0.78 | Normal |
| 04 | AI4I Fail | Fail | 0.917 | 0.78 | ANOMALY ALERT |
| 05 | SECOM Pass | Pass | 0.726 | 0.68 | ANOMALY ALERT |
| 06 | SECOM Pass | Pass | 0.447 | 0.68 | Normal |
| 07 | SECOM Fail | Pass | 0.737 | 0.68 | ANOMALY ALERT |
| 08 | Hidden OSF | Fail | 0.591 | 0.78 | Normal |
| 09 | Hidden OSF | Pass | 1.120 | 0.78 | ANOMALY ALERT |
| 10 | Hidden OSF | Pass | 0.775 | 0.78 | Normal |

The hidden OSF alert rate is 62.2%, so many unseen faults are still missed at the current threshold.

![Known and hidden OSF anomaly scores](assets/anomaly_scores.png)

## Limitations

- SECOM precision and recall are low for both formats. The dataset is noisy and imbalanced.
- The hidden OSF alert rate is 62.2%, so many unseen faults are missed.
- The random 256 sensor stress test did not cross the SECOM threshold. The normal score was 0.456 and the drift score was 0.534, below the 0.677 threshold.
- The 10 sample edge test shows false alerts and missed hidden OSF samples.
- This is a research prototype. It is not a production safety system.

## Setup

Python 3.10 or newer is recommended.

Windows:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The demo and prepared token path need numpy and onnxruntime. The CSV path also needs pandas. The full requirements file also covers the notebook.

## Web Test App

The repository includes a small browser test app. It loads the static INT8 ONNX model and the 10 notebook edge samples. It shows the true label, prediction, confidence, reconstruction error, anomaly score, threshold, and alert. Browser scores may differ slightly from the Python notebook because of the ONNX Runtime Web runtime.

The sample sensor map shows a grayscale view of the sensor signal. Use Draw normal, Draw spike, and Draw missing to paint sensors. Click and drag across cells to paint quickly. The model runs when you release the pointer.

The Load own data box accepts AI4I 14ch or SECOM 474ch values. Paste comma separated numbers or load the first data row from a CSV file. Blank or NaN values become missing sensors. The app scales and clips the values, builds the sensor patches, updates the map, and runs the model.

Save to table adds the active run with an optional label. Blank labels use Run 1, Run 2, and so on. Clear table removes all rows. Export CSV downloads the current table. Run all samples runs the built-in samples and any saved rows. The saved runs drift chart shows the anomaly score for each table row, the active threshold, and the alert points. Click a saved row to load it back into the top panel.

Run:

```text
python -m http.server 8000
```

Open http://localhost:8000

## Local CPU Inference

Run a random demo:

```text
python scripts/predict.py
```

Run a prepared token file:

```text
python scripts/predict.py --input path\to\tokens.npy --dataset ai4i
```

Run a raw AI4I CSV:

```text
python scripts/predict.py --csv path\to\ai4i2020.csv --dataset ai4i --row 0
```

Run a raw SECOM CSV:

```text
python scripts/predict.py --csv path\to\secom.csv --dataset secom --row 0
```

The script prints the prediction, confidence, reconstruction error, anomaly score, threshold, and alert. The calibration file is used for preprocessing, centroids, and thresholds.

Input formats:

- A prepared `.npy` file can have shape `[patches, 32]` or `[batch, patches, 32]`
- An AI4I CSV uses the raw columns from the dataset
- A SECOM CSV uses the 590 sensor columns, with optional `Time` and `Pass/Fail` columns
- Keep the SECOM sensor columns in the original order

## Repository Files

| File | Purpose |
| :--- | :--- |
| README.md | Project overview and results |
| requirements.txt | Python dependencies |
| .gitignore | Local files and data folder rules |
| LICENSE | MIT license |
| index.html | Browser test app |
| app.js | Browser app logic |
| samples.js | 10 edge test samples |
| notebooks/fab_drift.ipynb | Full training, export, and evaluation notebook |
| models/fab_drift_fp32.pt | PyTorch FP32 weights, 0.826 MB |
| models/fab_drift_fp32.onnx | FP32 ONNX model, 0.870 MB |
| models/fab_drift_int8.onnx | Static INT8 ONNX model, 0.409 MB |
| models/calibration.json | Preprocessing stats, centroids, and thresholds |
| scripts/predict.py | Local CPU inference script |
| assets/training_curves.png | Training and validation curves |
| assets/anomaly_scores.png | Known and hidden OSF score histogram |
| assets/attention_moe.png | Encoder attention and MoE routing |
| assets/benchmark.png | Model size, latency, and macro F1 chart |
| assets/demo.gif | Browser test app demo |

The notebook keeps its original export names. The files in this repository use the simple names above.

## Data Sources

- UCI SECOM: https://archive.ics.uci.edu/dataset/264/secom
- AI4I 2020: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Kaggle SECOM: https://www.kaggle.com/datasets/paresh2047/uci-semcom
- Kaggle AI4I: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020

The datasets are not included in this repository.

## License

MIT. See LICENSE.
