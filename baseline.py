"""Log the CAMS baseline (no training) once into both MLflow experiments / wandb projects."""
import matplotlib.pyplot as plt
import mlflow
import wandb

import utils

data = utils.load_data(utils.ALL_FEATURES)   # same rows as a default training run
test = data["test"]
params = utils.flat_params({"features": ["mod"]})
results = {}
for split in ["val", "test"]:
    for k, v in utils.metrics(data[split]["y"], data[split]["mod"]).items():
        results[f"final/{split}_{k}"] = v   # same keys as the training notebooks

mlflow.set_tracking_uri(utils.MLFLOW_URI)
mlflow.set_workspace("ka1176")

# wandb project -> MLflow experiment (must match the training notebooks)
for project, experiment in {"xgboost": "KSKD_demo_xgboost", "neural_network": "KSKD_demo_neural_network"}.items():
    mlflow.set_experiment(experiment)
    mlflow.start_run(run_name="CAMS baseline")
    wandb.init(entity="hereon-ksn-KSKDretreat", project=project, name="CAMS baseline", config=params)

    mlflow.log_params(params)
    mlflow.log_metrics(results)
    wandb.run.summary.update(results)
    for name, fig in {"scatter_test": utils.plot_scatter(test, test["mod"]),
                      "timeseries_test": utils.plot_timeseries(test, test["mod"])}.items():
        mlflow.log_figure(fig, f"{name}.png")
        wandb.log({name: wandb.Image(fig)})
        plt.close(fig)

    mlflow.end_run()
    wandb.finish()
