# MLflow + W&B demo

Train an XGBoost model and a small neural network to predict NO2 at Kieler Straße, Hamburg,
and log every run to both [MLflow @ DKRZ](https://mlflow.dkrz.de) and [Weights & Biases](https://wandb.ai).

## Installation (Levante)

```bash
module load python3
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In VS Code / Jupyter, select `.venv` as the notebook kernel.

## First-time login

### MLflow @ DKRZ

1. Log in at <https://mlflow.dkrz.de> with your DKRZ account and create an access token/password.
2. Store it in `~/.mlflow/credentials`:

   ```bash
   mkdir -p ~/.mlflow
   cat > ~/.mlflow/credentials <<EOF
   [mlflow]
   mlflow_tracking_username = $USER
   mlflow_tracking_password = <your-token>
   EOF
   chmod 600 ~/.mlflow/credentials
   ```

MLflow reads this file automatically, so it works in notebooks, scripts and SLURM jobs.

### Weights & Biases

1. Create an account at <https://wandb.ai> and ask to be added to the team `hereon-ksn-KSKDretreat`.
2. Copy your API key from <https://wandb.ai/authorize> and run:

   ```bash
   wandb login
   ```

   The key is saved in `~/.netrc`.

## Usage

| What | How |
|---|---|
| XGBoost | edit `config_xgboost.yaml`, run `train_xgboost.ipynb` |
| Neural network | edit `config_nn.yaml`, run `train_nn.ipynb` |
| Lorenz63 (non-ML example) | `lorenz63.ipynb` |
| XGBoost hyperparameter sweep | see below |

Give each run its own `run_name` in the config so you can find it in the GUIs.

