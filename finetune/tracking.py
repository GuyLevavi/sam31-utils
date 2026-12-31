"""What Ultralytics' MLflow callback leaves out: the console log, the remaining files, and the model registry.

A problem on the MLflow side is printed and never stops a training run.
"""
import json
import re
import traceback
from contextlib import contextmanager
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from ultralytics.utils import LOGGER
from ultralytics.utils.logger import ConsoleLogger

LOG = "console.log"


def attempt(what: str, function, *args) -> None:
    try:
        function(*args)
    except Exception as error:
        LOGGER.warning(f"MLflow: could not {what}, training is not affected: {error}")


@contextmanager
def recorded(out: Path):
    """Copy the console to console.log in the active run, also when the run fails, then upload every file in `out`.

    Yields a function that uploads the log so far."""
    run_id = mlflow.active_run().info.run_id
    client = mlflow.MlflowClient()
    console = ConsoleLogger(out / LOG)
    console.start_capture()

    def upload_log(*_):
        text = (out / LOG).read_text(encoding="utf-8") if (out / LOG).exists() else ""
        attempt("upload the log", client.log_text, run_id, re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text), LOG)  # without color codes

    try:
        yield upload_log
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        console.stop_capture()
        upload_log()
        attempt("upload all files", _upload_missing, client, run_id, out)


def _upload_missing(client: mlflow.MlflowClient, run_id: str, out: Path) -> None:
    """Ultralytics has already uploaded most of train/ to the top level, so only the rest goes up."""
    there = {item.path for item in client.list_artifacts(run_id)}
    for file in sorted(path for path in out.rglob("*") if path.is_file() and path.stat().st_size):
        target = file.relative_to(out)
        if target.parts[0] == "train":
            target = target.relative_to("train")
        if target.parts[0] not in there:
            folder = target.parent.as_posix().replace(".hydra", "settings")
            client.log_artifact(run_id, str(file), None if folder == "." else folder)


def write_summary(run_id: str, out: Path) -> None:
    """run.json: what the run was and scored, so that other tools can read a run folder without MLflow."""
    run, uri = mlflow.MlflowClient().get_run(run_id), mlflow.get_tracking_uri()
    page = f"{uri.rstrip('/')}/#/experiments/{run.info.experiment_id}/runs/{run_id}" if uri.startswith("http") else None
    params, tags = run.data.params, run.data.tags
    summary = {"name": run.info.run_name, "mlflow_run_id": run_id, "mlflow_url": page, "study": tags.get("study"),
               **{key: params.get(key) for key in ("dataset", "model", "ir")},
               **{key: int(params[key]) for key in ("clips", "seed", "imgsz") if key in params},
               "ignore": [name for name in params.get("ignore", "none").split(",") if name != "none"],
               "classes": None if params.get("classes") in (None, "None") else json.loads(params["classes"]),
               "scores": {k: v for k, v in run.data.metrics.items() if k.startswith(("metrics/", "rgb/", "ir/", "ir_inverted/", "model/"))}}
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def register(run_id: str, name: str | None) -> None:
    """Add the run's weights to the model registry as a new version of `name`, once per run."""
    if name:
        attempt("register the model", _register, run_id, name)


def _register(run_id: str, name: str) -> None:
    client = mlflow.MlflowClient()
    if client.search_model_versions(f"name = '{name}' and run_id = '{run_id}'"):
        return
    if "weights" not in {item.path for item in client.list_artifacts(run_id)}:  # listing a subfolder fails on MLflow 2 servers
        raise MlflowException("the run has no weights in MLflow")
    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    run = client.get_run(run_id)
    tags = {key: run.data.params[key] for key in ("model", "clips", "ir", "seed", "imgsz", "dataset") if key in run.data.params}
    scores = {"mAP": "metrics/mAP50-95B", "mAP_rgb": "rgb/mAP50-95", "mAP_ir": "ir/mAP50-95"}
    tags |= {key: f"{run.data.metrics[metric]:.3f}" for key, metric in scores.items() if metric in run.data.metrics}
    version = client.create_model_version(name, f"{run.info.artifact_uri}/weights", run_id, tags=tags, description=run.info.run_name)
    print(f"Registered as {name} version {version.version}")
