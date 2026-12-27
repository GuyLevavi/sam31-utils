"""Summarise the finished runs of one dataset: python report.py <dataset folder name> [tracking uri]

Prints mean and spread over seeds, and saves them as report.csv and report.png.
"""
import os
import sys
from pathlib import Path

import mlflow

MAP, SMALL = "metrics.metrics/mAP50-95B", "metrics.metrics/mAP_smallB"

if len(sys.argv) < 2:
    sys.exit(__doc__)
mlflow.set_tracking_uri(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
runs = mlflow.search_runs(experiment_names=[sys.argv[1]], filter_string="attributes.status = 'FINISHED'")
if runs.empty:
    sys.exit(f"No finished runs in experiment '{sys.argv[1]}'")
runs["model"] = runs["params.model"].map(lambda p: Path(p).stem)
runs["clips"] = runs["params.clips"].astype(int)
runs["imgsz"] = runs["params.imgsz"].astype(int)
table = runs.groupby(["model", "imgsz", "clips"]).agg(
    runs=(MAP, "size"), mAP=(MAP, "mean"), spread=(MAP, "std"), mAP_small=(SMALL, "mean"),
    ms=("metrics.model/speed_PyTorch_ms", "mean"), GFLOPs=("metrics.model/GFLOPs", "first"))
print(table.round(3).to_string())
table.to_csv("report.csv")
axis = None
for (model, imgsz), curve in table.reset_index().groupby(["model", "imgsz"]):
    axis = curve.plot(x="clips", y="mAP", yerr=curve["spread"].fillna(0).tolist(), marker="o", capsize=4, label=f"{model} @{imgsz}", ax=axis)
axis.set(xlabel="training clips", ylabel="mAP50-95 on the val clips", ylim=(0, None))
axis.figure.savefig("report.png", dpi=150, bbox_inches="tight")
