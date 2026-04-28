# saits_data_imoutation_v7

Data imputation sub-project for **Multivariate Time Series (MTS)** using the
**SAITS** (Self-Attention-based Imputation for Time Series) method, built on top
of the [PyPOTS](https://github.com/WenjieDu/PyPOTS) framework.

---

## Project structure

```
.
├── config.yaml          # Model, data and training configuration
├── main.py              # Pipeline entry point
├── requirements.txt     # Python dependencies
├── src/
│   ├── data_loader.py   # Dataset loading, missingness simulation, normalisation
│   ├── evaluation.py    # MAE / RMSE / MRE metrics
│   └── imputer.py       # SAITSImputer wrapper around PyPOTS
├── tests/
│   └── test_imputer.py  # Unit tests (pytest)
├── data/                # Place your dataset here
└── results/             # Saved model checkpoints
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare your dataset

Place a NumPy array file (`.npy`) of shape `(n_samples, n_steps, n_features)` in
the `data/` directory, then set `data.input_path` in `config.yaml`.

Alternatively a CSV file (2-D, rows = time steps, columns = features) is also
accepted and is automatically reshaped to `(1, n_rows, n_columns)`.

### 3. Configure the pipeline

Edit `config.yaml` to match your dataset dimensions and desired hyper-parameters:

```yaml
data:
  input_path: "data/dataset.npy"
  missing_rate: 0.1      # fraction of values to mask for evaluation

model:
  n_steps: 24            # time steps per window
  n_features: 6          # number of variables
  n_layers: 2
  d_model: 256
  n_heads: 4
  d_ffn: 128

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  device: "cpu"          # or "cuda"
```

### 4. Run the pipeline

```bash
python main.py --config config.yaml
```

Sample output:

```
[1/5] Loading dataset from 'data/dataset.npy' …
      Dataset shape: (1000, 24, 6)
[2/5] Splitting dataset …
      Train: (700, 24, 6)  Val: (100, 24, 6)  Test: (200, 24, 6)
[3/5] Introducing artificial missingness …
[4/5] Normalizing data …
[5/5] Training SAITS model …
      Running imputation on test set …

=== Evaluation Results ===
  MAE:  0.123456
  RMSE: 0.234567
  MRE:  0.045678
```

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

* Du, W. et al. (2023). **SAITS: Self-Attention-based Imputation for Time Series**.
  *Expert Systems with Applications*, 219, 119619.
  <https://doi.org/10.1016/j.eswa.2023.119619>
* PyPOTS: <https://github.com/WenjieDu/PyPOTS>
