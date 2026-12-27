#!/usr/bin/env python3
"""
eval_pseudo.py - score SAM 3.1 pseudo-labels (or any run) against human ground truth.

Answers RQ1/RQ2 of docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md: AP50, recall at a fixed precision and the
precision/recall of an export operating point, per class, per object-size bucket and per modality.

  python eval_pseudo.py --gt labels/eval_ir.csv --runs runs/cam3_* --map pedestrian:person \\
      --min-track-len 10 --skip-suspect --op-score 0.5 --json eval_ir.json

GT: a labeler export (.json / .zip, see gt_io.py) or a CSV video,frame,cls,x1,y1,x2,y2.
Runs are matched to GT videos by file stem (run.json's --video). Only frames present in the GT are scored, so
sparse labels (every 30th frame, say) are fine; a labeled frame with no objects must appear in the GT to count.

Size buckets use the GT box area in native pixels: tiny < 16^2, small < 32^2, medium < 96^2, large.
Modality comes from the run's shots (sam31_video.py --shots); frames without it count as "all" only.
Frames inside shot ignore zones (around colour<->IR switches) are dropped from both sides when the
<video>.shots.json is found next to the video.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt_io  # noqa: E402

BUCKETS = [("tiny", 16 ** 2), ("small", 32 ** 2), ("medium", 96 ** 2), ("large", float("inf"))]


def bucket(box):
    a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return next(name for name, hi in BUCKETS if a < hi)


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def match(preds, gts, iou_thr):
    """Greedy by score. -> list of (pred, matched_gt_or_None), set of matched gt indices."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["score"])
    if not gts:
        return [(preds[i], None) for i in order], set()
    ious = iou_matrix([preds[i]["box"] for i in order], [g["box"] for g in gts]) if order else np.zeros((0, len(gts)))
    used, out = set(), []
    for row, i in enumerate(order):
        best, bj = iou_thr, None
        for j in range(len(gts)):
            if j not in used and ious[row, j] >= best:
                best, bj = ious[row, j], j
        if bj is not None:
            used.add(bj)
        out.append((preds[i], gts[bj] if bj is not None else None))
    return out, used


def ap_and_curve(scored, n_gt):
    """scored: list of (score, is_tp). All-point interpolated AP (VOC/COCO style, one IoU)."""
    if n_gt == 0:
        return None, np.zeros(0), np.zeros(0), np.zeros(0)
    scored = sorted(scored, key=lambda t: -t[0])
    tp = np.array([t[1] for t in scored], float)
    s = np.array([t[0] for t in scored], float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, prec, rec, s


def summarize(scored, n_gt, at_precision, op_score):
    ap, prec, rec, s = ap_and_curve(scored, n_gt)
    out = dict(n_gt=n_gt, n_pred=len(scored), ap50=None if ap is None else round(ap, 4))
    if ap is not None and len(prec):
        ok = np.flatnonzero(prec >= at_precision)
        out[f"recall@P{at_precision}"] = round(float(rec[ok].max()), 4) if len(ok) else 0.0
        out[f"score@P{at_precision}"] = round(float(s[ok[np.argmax(rec[ok])]]), 4) if len(ok) else None
    sel = [t for t in scored if t[0] >= op_score]
    tp = sum(t[1] for t in sel)
    out["op"] = dict(score=op_score, n=len(sel), precision=round(tp / len(sel), 4) if sel else None,
                     recall=round(tp / n_gt, 4) if n_gt else None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True, nargs="+", help="labeler export (.json/.zip) or CSV; several allowed")
    p.add_argument("--runs", required=True, nargs="+", help="sam31_video.py output dirs")
    p.add_argument("--gt-class", default="object", help="class for GT annotations that have none")
    p.add_argument("--classes", default="", help="comma list to evaluate (default: classes in the GT)")
    p.add_argument("--map", default="", help="rename prompt->GT class, e.g. 'pedestrian:person,white van:car'")
    p.add_argument("--size", default="", help="WxH of the videos when runs have no RLE and no video file")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--min-score", type=float, default=0.0, help="drop predictions below this before scoring")
    p.add_argument("--min-track-len", type=int, default=1, help="drop tracks shorter than this (whole run)")
    p.add_argument("--skip-suspect", action="store_true", help="drop boxes the jump guard flagged")
    p.add_argument("--at-precision", type=float, default=0.9)
    p.add_argument("--op-score", type=float, default=0.5, help="operating point to report P/R at")
    p.add_argument("--json", default="", help="write the full result here")
    a = p.parse_args(argv)

    rename = {}
    for part in filter(None, a.map.split(",")):
        k, v = part.split(":")
        rename[k.strip()] = v.strip()
    size = tuple(int(v) for v in a.size.lower().split("x")) if a.size else None

    gts, labeled = [], defaultdict(set)
    for path in a.gt:
        recs, _, lab = gt_io.load_gt(path, a.gt_class)
        gts += recs
        for k, v in lab.items():
            labeled[k] |= v
    preds, mods, ignore = [], defaultdict(dict), defaultdict(list)
    for run in a.runs:
        recs, m = gt_io.load_run(run, size, rename)
        if not recs:
            continue
        key = recs[0]["video"]
        video = gt_io.run_video(run)
        if video:
            try:
                import vidio
                shots = vidio.load_shots(video)
                ignore[key] += [tuple(r) for s in (shots or {}).get("shots", []) for r in s.get("ignore", [])]
            except Exception:   # no shots file / unreadable: no ignore zones
                pass
        tl = Counter(r["track"] for r in recs)
        recs = [r for r in recs if r["score"] >= a.min_score and tl[r["track"]] >= a.min_track_len
                and not (a.skip_suspect and r["suspect"])]
        preds += recs
        mods[key].update(m)

    videos_gt, videos_pred = set(labeled), {r["video"] for r in preds}
    unmatched = sorted(videos_gt - videos_pred)
    if unmatched:
        print(f"!! GT videos with no run (all their GT counts as missed): {', '.join(unmatched)}")
    classes = [c for c in a.classes.split(",") if c] or sorted({g["cls"] for g in gts})

    def keep(r):
        return r["frame"] in labeled.get(r["video"], ()) and not any(lo <= r["frame"] < hi for lo, hi in ignore[r["video"]])

    gt_by = defaultdict(list)
    for g in gts:
        if keep(g) and g["cls"] in classes:
            g["mod"] = mods[g["video"]].get(g["frame"])
            g["bucket"] = bucket(g["box"])
            gt_by[(g["video"], g["frame"], g["cls"])].append(g)
    pred_by = defaultdict(list)
    for r in preds:
        if keep(r) and r["cls"] in classes:
            pred_by[(r["video"], r["frame"], r["cls"])].append(r)

    # match once; each pred carries (score, tp, bucket, mod), each gt its bucket and mod
    pairs, all_gt = [], []
    for key in set(gt_by) | set(pred_by):
        ms, _ = match(pred_by.get(key, []), gt_by.get(key, []), a.iou)
        for pr, g in ms:
            pairs.append(dict(cls=key[2], score=pr["score"], tp=g is not None,
                              bucket=g["bucket"] if g else bucket(pr["box"]), mod=pr.get("mod") or (g or {}).get("mod")))
        all_gt += gt_by.get(key, [])

    def group(fn_p, fn_g):
        sc = [(q["score"], q["tp"]) for q in pairs if fn_p(q)]
        return summarize(sc, sum(1 for g in all_gt if fn_g(g)), a.at_precision, a.op_score)

    result = dict(args=vars(a), frames_scored=sum(len(v) for v in labeled.values()), classes={})
    for c in classes + ["__all__"]:
        isc = (lambda x, c=c: c == "__all__" or x["cls"] == c)
        entry = dict(all=group(isc, isc), size={}, modality={})
        for b, _ in BUCKETS:
            entry["size"][b] = group(lambda q, b=b, isc=isc: isc(q) and q["bucket"] == b,
                                     lambda g, b=b, isc=isc: isc(g) and g["bucket"] == b)
        for m in sorted({g.get("mod") for g in all_gt if g.get("mod")} | {q["mod"] for q in pairs if q["mod"]}):
            entry["modality"][m] = group(lambda q, m=m, isc=isc: isc(q) and q["mod"] == m,
                                         lambda g, m=m, isc=isc: isc(g) and g.get("mod") == m)
        result["classes"][c] = entry

    rk = f"recall@P{a.at_precision}"
    print(f"{result['frames_scored']} labeled frames, IoU {a.iou}, operating point score >= {a.op_score}")
    print(f"{'class':<14}{'group':<14}{'GT':>7}{'pred':>8}{'AP50':>8}{rk:>14}{'op P':>8}{'op R':>8}")
    for c, e in result["classes"].items():
        rows = [("all", e["all"])] + [(f"size:{k}", v) for k, v in e["size"].items() if v["n_gt"] or v["n_pred"]] \
            + [(f"mod:{k}", v) for k, v in e["modality"].items()]
        for name, v in rows:
            fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
            print(f"{c:<14}{name:<14}{v['n_gt']:>7}{v['n_pred']:>8}{fmt(v['ap50']):>8}{fmt(v.get(rk)):>14}"
                  f"{fmt(v['op']['precision']):>8}{fmt(v['op']['recall']):>8}")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2))
        print(f"-> {a.json}")
    return result


if __name__ == "__main__":
    main()
