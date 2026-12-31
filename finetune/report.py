"""Summarise the finished runs of one dataset: python report.py <dataset folder name> [tracking uri]

Prints mean and spread over seeds, on all val images and on the RGB and IR ones, and saves them as report.csv and report.png.
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

SCORES = {"mAP": "metrics/mAP50-95B", "mAP_rgb": "rgb/mAP50-95", "mAP_ir": "ir/mAP50-95",
          "mAP_ir_inverted": "ir_inverted/mAP50-95"}
OTHER = {"small": "metrics/mAP_smallB", "small_rgb": "rgb/mAP_small", "small_ir": "ir/mAP_small",
         "ms": "model/speed_PyTorch_ms", "GFLOPs": "model/GFLOPs"}

if len(sys.argv) < 2:
    sys.exit(__doc__)
mlflow.set_tracking_uri(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
runs = mlflow.search_runs(experiment_names=[sys.argv[1]], filter_string="attributes.status = 'FINISHED'")
if runs.empty:
    sys.exit(f"No finished runs in experiment '{sys.argv[1]}'")
runs = runs.sort_values("start_time").drop_duplicates("tags.key", keep="last")  # after a label change only the new run counts
runs["model"] = runs["params.model"].map(lambda p: Path(p).stem)
runs["ir"] = runs.get("params.ir", pd.Series(index=runs.index, dtype=object)).fillna("as_is")  # runs from before the setting
classes = runs.get("params.classes", pd.Series(index=runs.index, dtype=object)).fillna("None")
ignored = runs.get("params.ignore", pd.Series(index=runs.index, dtype=object)).fillna("none")
runs["classes"] = classes.radd("classes ").replace("classes None", "all").where(ignored == "none", "no " + ignored)
runs["clips"] = runs["params.clips"].astype(int)
runs["imgsz"] = runs["params.imgsz"].astype(int)
for name, metric in {**SCORES, **OTHER}.items():
    runs[name] = pd.to_numeric(runs.get(f"metrics.{metric}", pd.Series(index=runs.index, dtype=float)))
    runs[name] = runs[name].where(runs[name] >= 0)  # -1 = no objects of that size
groups = runs.groupby(["model", "classes", "ir", "imgsz", "clips"])
mean, spread = groups[[*SCORES, *OTHER]].mean(), groups[[*SCORES]].std()
table = mean[[*SCORES]].join(spread.add_suffix("_spread")).join(mean[[*OTHER]])
table.insert(0, "runs", groups.size())
table = table.dropna(axis="columns", how="all")
print(table.round(3).to_string())
table.to_csv("report.csv")


def label(model: str, classes: str, ir: str, imgsz: int) -> str:
    return f"{model} @{imgsz}" + ("" if classes == "all" else f", {classes}") + ("" if ir == "as_is" else f", IR {ir}")


figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for (model, classes, ir, imgsz), curve in table.reset_index().groupby(["model", "classes", "ir", "imgsz"]):
    error = spread.loc[(model, classes, ir, imgsz), "mAP"].fillna(0).tolist()
    curve.plot(x="clips", y="mAP", yerr=error, marker="o", capsize=4, label=label(model, classes, ir, imgsz), ax=left)
left.set(xlabel="training clips", ylabel="mAP50-95", title="All val images", ylim=(0, None))
most = mean.index.get_level_values("clips").max()
shown = [name for name in SCORES if name in table]
bars, errors = (part.xs(most, level="clips")[shown] for part in (mean, spread.fillna(0)))
bars.index = errors.index = [label(*key) for key in bars.index]
bars.plot.barh(xerr=errors, capsize=3, ax=right)
right.invert_yaxis()
right.set(xlabel="mAP50-95", title=f"Trained on {most} clips")
figure.savefig("report.png", dpi=150)
