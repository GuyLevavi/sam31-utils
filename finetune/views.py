"""Ready-made MLflow views of one experiment, linked from its description.

MLflow has no call for this: a view shared from its page is an experiment tag that holds the page's settings, so the same
tags are written here. Checked with MLflow 2.22 and 3.19. If another version ignores them, the links open the plain list.
"""
import base64
import json
import zlib

import mlflow

NOTE, LINE = "mlflow.note.content", "**Views:** "
PARAMS = ["model", "clips", "ir", "seed", "imgsz"]
SCORES = ["metrics/mAP50-95B", "rgb/mAP50-95", "ir/mAP50-95", "metrics/mAP_smallB", "ir/mAP_small"]


def bar(metric: str) -> dict:
    return {"type": "BAR", "metricKey": metric, "runsCountToCompare": 20}


def line(*metrics: str) -> dict:
    return {"type": "LINE", "metricKey": metrics[0], "selectedMetricKeys": list(metrics), "xAxisKey": "step", "lineSmoothness": 0,
            "scaleType": "linear", "xAxisScaleType": "linear", "runsCountToCompare": 20}


def clips_against(metric: str) -> dict:
    return {"type": "SCATTER", "xaxis": {"key": "clips", "type": "PARAM"}, "yaxis": {"key": metric, "type": "METRIC"}, "runsCountToCompare": 100}


# key: (name, what it answers, charts, parameters to average over seeds by)
VIEWS = {
    "best": ("Best runs", "best score first", [], []),
    "models": ("Models", "averaged over seeds", [bar(score) for score in SCORES], ["model", "ir", "clips"]),
    "labels": ("More labels", "score by number of clips", [clips_against(score) for score in SCORES[:4]], []),
    "curves": ("Training curves", "finished or overfitting?",
               [line(SCORES[0]), line("train/box_loss", "val/box_loss"), line("train/cls_loss", "val/cls_loss"), line("metrics/recallB", "metrics/precisionB")], []),
    "speed": ("Speed", "waiting for data?",
              [line("speed/images_per_s"), line("speed/data_wait_pct"), line("speed/val_pct"), line("speed/peak_vram_reserved_GiB"), bar("model/speed_PyTorch_ms")], []),
}


def write(experiment_id: str) -> None:
    client = mlflow.MlflowClient()
    links = []
    for key, (name, about, charts, group) in VIEWS.items():
        state = {  # every setting of the page: MLflow 2 fails on a view that lacks one
            "searchFilter": "", "orderByKey": f"metrics.`{SCORES[0]}`", "orderByAsc": False, "startTime": "ALL", "lifecycleFilter": "Active",
            "datasetsFilter": [], "modelVersionFilter": "All Runs",
            "selectedColumns": [f"params.`{p}`" for p in PARAMS] + [f"metrics.`{m}`" for m in SCORES],
            "columnOrder": [], "columnWidths": {}, "runsExpanded": {}, "runsPinned": [], "runsHidden": [], "runsVisibilityMap": {},
            "viewMaximized": False, "runListHidden": False, "groupsExpanded": {}, "autoRefreshEnabled": True,
            "globalLineChartConfig": {"xAxisKey": "step", "lineSmoothness": 0, "selectedXAxisMetricKey": ""},
            "runsHiddenMode": "SHOWALL", "useGroupedValuesInCharts": True, "hideEmptyCharts": True, "isAccordionReordered": True,
            "groupBy": {"aggregateFunction": "average", "groupByKeys": [{"mode": "param", "groupByData": p} for p in group]} if group else None,
        }
        if charts:
            state["compareRunSections"] = [{"uuid": key, "name": name, "display": True, "isReordered": True}]
            state["compareRunCharts"] = [{**chart, "uuid": f"{key}-{i}", "metricSectionId": key, "deleted": False, "isGenerated": False}
                                         for i, chart in enumerate(charts)]
        packed = "deflate;" + base64.b64encode(zlib.compress(json.dumps(state).encode())).decode()
        client.set_experiment_tag(experiment_id, f"mlflow.sharedViewState.{key}", packed)
        mode = "CHART" if charts else "TABLE"
        links.append(f"[{name}](#/experiments/{experiment_id}/runs?viewStateShareKey={key}&compareRunsMode={mode}) ({about})")
    note = client.get_experiment(experiment_id).tags.get(NOTE, "")
    kept = [line for line in note.splitlines() if not line.startswith(LINE)]  # what someone wrote stays
    client.set_experiment_tag(experiment_id, NOTE, "\n".join([LINE + " · ".join(links), *kept]))
