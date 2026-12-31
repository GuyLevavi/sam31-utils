"""See where your finetunes are right and wrong: val images with your labels and every run's boxes, in FiftyOne.

    python finetunes.py runs=/path/to/finetune/runs      # finds the finished runs; no model runs again
    python app.py                                        # look

Reads the predictions.json that Ultralytics saves for best.pt. Run it again after new trainings: runs that are in FiftyOne
already are kept. Runs on the same export share one dataset, named finetunes_<export folder>.
"""
import csv
import json
import os
import re
from pathlib import Path

os.environ.setdefault("FIFTYONE_DO_NOT_TRACK", "true")

import fiftyone as fo
import hydra
import numpy as np
from fiftyone import ViewField as F
from omegaconf import DictConfig
from PIL import Image
from ultralytics.utils import YAML

from layout import add_workspace, color_per_model, remember, save_views, tidy
from looks import FINETUNE_LOOKS, finetune_view, match, same_object


def find_runs(folder: Path, only: str | None) -> list[dict]:
    """Every run folder with val predictions, oldest first, with what it was trained from."""
    runs, taken = [], set()
    for found in sorted(folder.rglob("train/predictions.json"), key=lambda p: p.stat().st_mtime):
        home = found.parent.parent
        about = json.loads((home / "run.json").read_text()) if (home / "run.json").exists() else {}
        hydra_file = home / ".hydra/config.yaml"
        used = {**(YAML.load(hydra_file) if hydra_file.exists() else {}), **about}
        data = YAML.load(home / "data.yaml")
        clips = used.get("clips") or len({re.sub(r"_f?\d+$", "", Path(line).stem)
                                          for line in (home / "train.txt").read_text().split("\n") if line})
        ir = used.get("ir") or "as_is"
        name = about.get("name") or f"{Path(str(used.get('model', 'model'))).stem}_{clips}clips_s{used.get('seed', 0)}" + (
            "" if ir == "as_is" else f"_{ir}")
        name = re.sub(r"\W+", "_", name).strip("_").lower()     # FiftyOne field names allow no other characters
        name = name if name[:1].isalpha() else f"run_{name}"
        if only and not re.search(only, name):
            continue
        number, unique = 2, name
        while unique in taken:
            unique, number = f"{name}_{number}", number + 1
        taken.add(unique)
        runs.append({"name": unique, "folder": str(home), "written": found.stat().st_mtime, "data": data, "ir": ir,
                     "model": Path(str(used.get("model", ""))).stem, "clips": clips, "seed": used.get("seed"),
                     "classes": about.get("classes"), "url": about.get("mlflow_url"), "scores": about.get("scores") or last_scores(home)})
    return runs


def last_scores(home: Path) -> dict:
    """mAP50-95 of the best epoch, for runs without run.json."""
    path = home / "train/results.csv"
    if not path.exists():
        return {}
    rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(path.open())]
    values = [float(row["metrics/mAP50-95(B)"]) for row in rows if row.get("metrics/mAP50-95(B)")]
    return {"metrics/mAP50-95B": max(values)} if values else {}


def score(run: dict, part: str) -> float | None:
    """mAP50-95 on all val images, or the rgb or ir ones."""
    names = {"all": ("metrics/mAP50-95B", "metrics/mAP50-95(B)")}.get(part, (f"{part}/mAP50-95",))
    return next((run["scores"][n] for n in names if n in run["scores"]), None)


def size_group(width: float, height: float, borders: list[int]) -> str:
    """'a <16 px', 'b 16-32 px', ...: the letter keeps them in order in the sidebar."""
    side = (width * height) ** 0.5
    i = sum(side >= b for b in borders)
    text = f"<{borders[0]}" if i == 0 else f">{borders[-1]}" if i == len(borders) else f"{borders[i - 1]}-{borders[i]}"
    return f"{'abcdefgh'[i]} {text} px"


def add_images(dataset: fo.Dataset, export: Path, names: list[str], borders: list[int]) -> None:
    """The val images with your labels, once."""
    tags = {}
    if (export / "frames.csv").exists():
        tags = {Path(row["image"]).stem: row for row in csv.DictReader((export / "frames.csv").open())}
    done, samples = set(dataset.values("filepath")), []
    for path in sorted((export / "images/val").glob("*.jpg")):
        if str(path) in done:
            continue
        with Image.open(path) as image:
            width, height = image.size
        boxes, text = [], export / "labels/val" / f"{path.stem}.txt"
        for line in text.read_text().splitlines() if text.exists() else []:
            c, x, y, w, h = (float(v) for v in line.split()[:5])
            boxes.append(fo.Detection(label=names[int(c)], bounding_box=[x - w / 2, y - h / 2, w, h],
                                      size=size_group(w * width, h * height, borders)))
        row = tags.get(path.stem, {})
        clip, _, frame = path.stem.rpartition("_f")
        samples.append(fo.Sample(filepath=str(path), clip=row.get("clip") or clip, frame=int(row.get("frame") or frame or 0),
                                 modality=row.get("modality") or "unknown", objects=len(boxes),
                                 metadata=fo.ImageMetadata(width=width, height=height),
                                 labels=fo.Detections(detections=boxes)))
    if samples:
        dataset.add_samples(samples, progress=False)


def add_boxes(dataset: fo.Dataset, run: dict, names: list[str], cfg: DictConfig) -> None:
    """One run's boxes from its predictions.json, in the field named after the run."""
    ids, paths, widths, heights = dataset.values(["id", "filepath", "metadata.width", "metadata.height"])
    size = {Path(p).stem: (i, w, h) for i, p, w, h in zip(ids, paths, widths, heights)}
    boxes = {i: [] for i in ids}
    for p in json.loads(Path(run["folder"], "train/predictions.json").read_text()):
        stem = Path(p["file_name"]).stem
        if p["score"] < cfg.min_conf or stem not in size:
            continue
        i, width, height = size[stem]
        x, y, w, h = p["bbox"]
        boxes[i].append(fo.Detection(label=names[p["category_id"] - 1], confidence=p["score"],     # Ultralytics counts from 1
                                     bounding_box=[x / width, y / height, w / width, h / height],
                                     size=size_group(w, h, cfg.sizes)))
    dataset.set_values(run["name"], {i: fo.Detections(detections=b) for i, b in boxes.items()}, key_field="id")


def best_cut(correct: np.ndarray, confidence: np.ndarray, objects: int) -> float:
    """The confidence at which a run balances misses and false alarms best (highest F1)."""
    if not correct.any():
        return 1.0
    order = np.argsort(-confidence)
    hits = np.cumsum(correct[order])
    f1 = 2 * hits / (np.arange(1, len(hits) + 1) + objects)
    return float(confidence[order][f1.argmax()])


def judge(dataset: fo.Dataset, run: dict, names: list[str], cfg: DictConfig) -> dict:
    """Match a run's boxes with your labels once, so that any confidence can be judged later without matching again.

    Boxes are matched from the surest down, so a weaker box never changes the match of a surer one. Hence for every confidence:
    a label is found if its box in `sure_<run>` is that sure, and a box with right=False that is that sure is a false alarm.
    """
    name, learned = run["name"], names if run["classes"] is None else [names[c] if isinstance(c, int) else c for c in run["classes"]]
    boxes, sure, labels = (dataset.values(f) for f in (f"{name}.detections", f"{name}.detections.confidence", "labels.detections"))
    right, matched = [], []
    for mine, confidence, theirs in zip(boxes, sure, labels):
        theirs = [(d.label, d.bounding_box) for d in theirs or []]
        known = [i for i, (label, _) in enumerate(theirs) if label in learned]      # a class left out of training is not missed
        hits, found = match([(d.label, d.bounding_box) for d in mine or []], confidence or [], [theirs[i] for i in known], cfg.match_iou)
        right.append(hits)
        matched.append([None] * len(theirs))
        for i, c in zip(known, found):
            matched[-1][i] = c
    dataset.set_values(f"{name}.detections.right", right)
    dataset.set_values(f"labels.detections.sure_{name}", matched)

    correct = np.array([r for frame in right for r in frame], bool)
    boxes = np.array([c for frame in sure for c in frame or []], float)
    kinds = np.array([m for m, frame in zip(dataset.values("modality"), matched) for _ in frame])
    found_at = np.array([-1 if c is None else c for frame in matched for c in frame], float)
    cut = best_cut(correct, boxes, int((found_at >= 0).sum()))
    if cfg.evaluation_panel:        # the same once more by FiftyOne, at that cut, for its Model Evaluation panel
        view = dataset.select_fields(["labels", name]).filter_labels("labels", F("label").is_in(learned), only_matches=False)
        view.filter_labels(name, F("confidence") >= cut, only_matches=False).evaluate_detections(
            name, gt_field="labels", eval_key=f"eval_{name}", iou=cfg.match_iou, progress=False)

    def found(part: np.ndarray) -> float | None:
        part = part & (found_at >= 0)
        return float((found_at[part] >= cut).mean()) if part.any() else None
    return {"cut": cut, "found": found(np.ones(len(found_at), bool)), "found_rgb": found(kinds == "rgb"), "found_ir": found(kinds == "ir"),
            "right": float(correct[boxes >= cut].mean()) if (boxes >= cut).any() else None}


def second_opinions(dataset: fo.Dataset, runs: list[dict], iou: float) -> None:
    """On every box, how many other runs have the same object at their own best cut."""
    boxes = {}
    for r in runs:
        parts = (dataset.values(f"{r['name']}.detections.{p}") for p in ("label", "bounding_box", "confidence"))
        boxes[r["name"]] = [list(zip(*(x or [] for x in frame))) for frame in zip(*parts)]
    sure = {r["name"]: [[b[:2] for b in frame if b[2] >= r["cut"]] for frame in boxes[r["name"]]] for r in runs}
    for name, frames in boxes.items():
        votes = []
        for i, frame in enumerate(frames):
            others = [same_object([b[:2] for b in frame], sure[o][i], iou).any(1) for o in sure if o != name]
            votes.append(np.sum(others, axis=0).astype(int).tolist() if others else [0] * len(frame))
        dataset.set_values(f"{name}.detections.other_runs", votes)


def table(runs: list[dict]) -> str:
    """The runs as Markdown, for the terminal and the App."""
    number = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
    share = lambda v: "" if v is None else f"{v:.0%}"  # noqa: E731
    lines = ["| run | mAP50-95 | RGB | IR | found | RGB | IR | right | best cut | IR in training |", "|---" * 10 + "|"]
    for r in runs:
        name = f"[{r['name']}]({r['url']})" if r.get("url") else r["name"]
        lines.append("| " + " | ".join([name, *(number(score(r, part)) for part in ("all", "rgb", "ir")), share(r["found"]),
                                        share(r["found_rgb"]), share(r["found_ir"]), share(r["right"]), f"{r['cut']:.2f}", r["ir"]]) + " |")
    return "\n".join(lines)


def build(export: Path, runs: list[dict], cfg: DictConfig) -> None:
    names = runs[0]["data"]["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    dataset = fo.load_dataset(re.sub(r"\W+", "_", f"finetunes_{export.name}"), create_if_necessary=True)
    dataset.persistent = True
    settings = {"match_iou": cfg.match_iou, "min_conf": cfg.min_conf, "sizes": list(cfg.sizes),
                "labels": max((p.stat().st_mtime for p in (export / "labels/val").glob("*.txt")), default=0)}     # corrected since?
    if dataset.info.get("settings", settings) != settings:
        dataset.clear()                                     # everything here can be read again from the runs folder
        for name in dataset.info.get("runs", {}):
            dataset.delete_sample_field(name)
        remember(dataset, runs={})
    remember(dataset, settings=settings)
    add_images(dataset, export, names, list(cfg.sizes))
    if not len(dataset):
        print(f"{export}: no val images, skipped")
        return

    known = dict(dataset.info.get("runs", {}))
    for gone in set(known) - {r["name"] for r in runs}:
        dataset.delete_sample_field(gone)
        if dataset.has_evaluation(f"eval_{gone}"):
            dataset.delete_evaluation(f"eval_{gone}")
        dataset.delete_sample_field(f"labels.detections.sure_{gone}")
        del known[gone]
    for i, run in enumerate(runs, 1):
        old = known.get(run["name"], {})
        if (old.get("folder"), old.get("written")) == (run["folder"], run["written"]):
            run |= {k: old[k] for k in ("cut", "found", "found_rgb", "found_ir", "right")}
        else:
            print(f"[{i}/{len(runs)}] {run['name']}", flush=True)
            if dataset.has_evaluation(f"eval_{run['name']}"):       # trained again under the same name, or stopped halfway
                dataset.delete_evaluation(f"eval_{run['name']}")
            add_boxes(dataset, run, names, cfg)
            run |= judge(dataset, run, names, cfg)
        known[run["name"]] = {k: v for k, v in run.items() if k != "data"}
    runs = sorted(runs, key=lambda r: score(r, "all") or 0, reverse=True)
    order = [r["name"] for r in runs]
    second_opinions(dataset, runs, cfg.match_iou)
    remember(dataset, kind="finetunes", runs=known, models=order, cuts={r["name"]: r["cut"] for r in runs}, table=table(runs))
    sure, best = dataset.info["cuts"], order[0]
    looks = {f"{i} {what}": (finetune_view(dataset, sure, show, best), text.format(run=best))
             for i, (show, (what, text)) in enumerate(FINETUNE_LOOKS.items(), 1)}
    save_views(dataset, looks)
    add_workspace(dataset, "compare", {"Model Evaluation": "model_evaluation_panel_builtin"}, 0.5)
    for r in runs:                                      # seen when the mouse is on the run in the sidebar
        field = dataset.get_field(r["name"])
        field.description = f"{r['model']}, {r['clips']} clips, IR {r['ir']}, best cut {r['cut']:.2f}"
        field.info = {k: r[k] for k in ("url", "folder", "seed") if r.get(k) is not None}
        field.save()
    tidy(dataset, {"your labels": ["labels"], "runs, best first": order, "image": ["modality", "clip", "frame", "objects"]},
         shown=["labels", best, "modality"], colors={"labels": "#ffffff", **color_per_model(order)})
    print(f"\n{dataset.name}: {len(dataset)} val images, {len(runs)} runs\n\n{table(runs)}\n")


@hydra.main(version_base="1.3", config_path="conf", config_name="finetunes")
def main(cfg: DictConfig) -> None:
    runs = find_runs(Path(cfg.runs).resolve(), cfg.only)
    if not runs:
        raise SystemExit(f"No finished runs in {cfg.runs}: looked for train/predictions.json, which train.save_json=true writes")
    for export in sorted({r["data"]["path"] for r in runs}):
        if Path(export, "images/val").is_dir():
            build(Path(export), [r for r in runs if r["data"]["path"] == export], cfg)
        else:
            print(f"{export}: images/val is not there any more, so its runs are skipped")
    print("Ready: python app.py")


if __name__ == "__main__":
    main()
