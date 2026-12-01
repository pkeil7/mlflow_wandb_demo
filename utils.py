"""Helpers for data loading, models, metrics and logging. No need to read this during the demo."""
import time

import lightning as L
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import wandb
import xarray as xr
from lightning.pytorch.loggers import MLFlowLogger, WandbLogger
from mlflow.entities import Metric

DATA_PATH = "/work/gg0302/g260116/UrbanXACt/grid_data/station_data/bil_100/hamburg/jan26/dehh064.nc"
MLFLOW_URI = "https://mlflow.dkrz.de"

ALL_FEATURES = ["mod", "unixtime", "hour", "daytype", "era5_blh", "era5l_t2m",
                "era5l_sp", "era5l_rh", "era5l_ws", "era5l_wd"]
CYCLIC = {"hour": 24.0, "era5l_wd": 360.0}            # feature -> period
TIMESERIES_WINDOW = ("2023-01-16", "2023-01-23")      # fixed test window for plots


# ---------------------------------------------------------------- data
def encode_features(df, features):
    X = pd.DataFrame(index=df.index)
    for f in features:
        if f in CYCLIC:
            angle = 2 * np.pi * df[f] / CYCLIC[f]
            X[f + "_sin"], X[f + "_cos"] = np.sin(angle), np.cos(angle)
        elif pd.api.types.is_datetime64_any_dtype(df[f]):   # xarray decodes "hours since 1970" to datetime
            X[f] = (df[f] - pd.Timestamp("1970-01-01")) / pd.Timedelta(hours=1)
        else:
            X[f] = df[f]
    return X.astype("float32")


def load_data(features):
    unknown = set(features) - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {unknown}. Available: {ALL_FEATURES}")

    ds = xr.open_dataset(DATA_PATH)
    df = ds[list(dict.fromkeys(["obs", "mod", *features]))].to_dataframe()
    X = encode_features(df, features)

    valid = df["obs"].notna() & X.notna().all(axis=1)
    X, df = X[valid], df[valid]

    years = df.index.year
    splits = {"train": years <= 2021, "val": years == 2022, "test": years >= 2023}
    return {name: {"X": X[m], "y": df["obs"][m], "mod": df["mod"][m]} for name, m in splits.items()}


def resolve_device(device):
    if device == "auto":
        return "gpu" if torch.cuda.is_available() else "cpu"
    return device


# ---------------------------------------------------------------- neural network
class ZScore:
    """z-score normalisation of inputs and target, fitted on the training set."""

    def __init__(self, train):
        self.x_mean, self.x_std = train["X"].mean(), train["X"].std().replace(0, 1)
        self.y_mean, self.y_std = train["y"].mean(), train["y"].std()

    def _x(self, X):
        return torch.tensor(((X - self.x_mean) / self.x_std).values, dtype=torch.float32)

    def loader(self, split, batch_size, shuffle=False):
        y = torch.tensor(((split["y"] - self.y_mean) / self.y_std).values, dtype=torch.float32)
        ds = torch.utils.data.TensorDataset(self._x(split["X"]), y)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    @torch.no_grad()
    def predict(self, model, split):
        model.eval()
        pred = model(self._x(split["X"]).to(model.device)).cpu().numpy()
        return pred * self.y_std + self.y_mean


class MLP(L.LightningModule):
    def __init__(self, n_inputs, hidden_layers, dropout, batchnorm, learning_rate, weight_decay):
        super().__init__()
        layers, n = [], n_inputs
        for h in hidden_layers:
            layers.append(torch.nn.Linear(n, h))
            if batchnorm:
                layers.append(torch.nn.BatchNorm1d(h))
            layers += [torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            n = h
        layers.append(torch.nn.Linear(n, 1))
        self.net = torch.nn.Sequential(*layers)
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.history = {"train_loss": [], "val_loss": []}   # per-epoch losses for the notebook plot
        self._batch_losses = {"train": [], "val": []}

    def _epoch_end(self, name):
        losses = self._batch_losses[name]
        if losses and not self.trainer.sanity_checking:
            self.history[f"{name}_loss"].append(float(np.mean(losses)))
        losses.clear()

    def on_train_epoch_end(self):
        self._epoch_end("train")

    def on_validation_epoch_end(self):
        self._epoch_end("val")

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def _step(self, batch, name):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self(x), y)
        self._batch_losses[name].append(loss.item())
        self.log(f"{name}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)


# ---------------------------------------------------------------- metrics
def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    return {"rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "corr": float(np.corrcoef(y, pred)[0, 1])}


# ---------------------------------------------------------------- tracking (MLflow + wandb)
def flat_params(cfg):
    params = {"seed": cfg.get("seed"),
              "features": ",".join(cfg["features"]), "n_features": len(cfg["features"])}
    for f in ALL_FEATURES:                      # one flag per feature -> easy filtering in the GUIs
        params[f"use_{f}"] = f in cfg["features"]
    params.update(cfg.get("hyperparameters", {}))
    return params


def lightning_loggers():
    """Lightning loggers attached to the already running MLflow / wandb runs."""
    run = mlflow.active_run()
    exp_name = mlflow.get_experiment(run.info.experiment_id).name
    return [MLFlowLogger(experiment_name=exp_name, tracking_uri=MLFLOW_URI, run_id=run.info.run_id),
            WandbLogger(experiment=wandb.run)]


def log_curves(curves):
    """Log per-step curves, e.g. {"train_rmse": [...], "val_rmse": [...]}."""
    ts = int(time.time() * 1000)
    batch = [Metric(k, float(v), ts, i) for k, vals in curves.items() for i, v in enumerate(vals)]
    client, run_id = mlflow.MlflowClient(), mlflow.active_run().info.run_id
    for i in range(0, len(batch), 1000):        # MLflow batch limit
        client.log_batch(run_id, metrics=batch[i:i + 1000])
    for step in range(len(next(iter(curves.values())))):
        wandb.log({k: float(v[step]) for k, v in curves.items()}, step=step)


def show_curves(curves, xlabel, ylabel):
    """Plot learning curves in the notebook (they are logged separately)."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, values in curves.items():
        ax.plot(values, label=name)
    ax.set(xlabel=xlabel, ylabel=ylabel, title="Learning curve")
    ax.legend()
    plt.show()


def plot_scatter(test, pred):
    pred = np.asarray(pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(test["y"], pred, s=2, alpha=0.3)
    lim = [0, max(test["y"].max(), pred.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlabel="observed NO2 [ug/m3]", ylabel="predicted NO2 [ug/m3]", title="Test set 2023")
    return fig


def plot_timeseries(test, pred):
    pred = pd.Series(np.asarray(pred), index=test["y"].index)
    w = slice(*TIMESERIES_WINDOW)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test["y"][w], "k", label="observed")
    ax.plot(test["mod"][w], color="tab:gray", ls="--", label="CAMS")
    ax.plot(pred[w], color="tab:red", label="model")
    ax.set(ylabel="NO2 [ug/m3]", title="Test set time series")
    ax.legend()
    fig.autofmt_xdate()
    return fig


def plot_feature_importance(names, importances):
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(np.asarray(names)[order], np.asarray(importances)[order])
    ax.set(xlabel="importance (gain)", title="Feature importance")
    fig.tight_layout()
    return fig
