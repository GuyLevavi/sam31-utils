#!/usr/bin/env python3
"""
pe_embed.py - PE-Core embeddings for video search (frames + SAM 3.1 tracks), offline.

  check    load the model, embed one frame/image and a few texts, print similarities
  frames   sample videos at --fps, embed whole frames            -> <index>/frames_*.npy
  tracks   embed object crops from sam31_video.py runs (per track) -> <index>/tracks_*.npy
  search   text / image / "more like row N" search + contact-sheet JPG
  cluster  k-means over an index, contact sheet per cluster (discover what's in the archive)

Examples
  python pe_embed.py check  --video cam1.mp4 --texts "a person,a car,a thermal image,an empty road"
  python pe_embed.py frames --videos /data/*.mp4 --fps 1 --index idx/
  python pe_embed.py tracks --runs runs/cam1 runs/cam2 --index idx/
  python pe_embed.py search --index idx/ --text "person climbing a fence at night" --k 24 --sheet hits.jpg
  python pe_embed.py search --index idx/ --kind tracks --like 1234 --modality ir --sheet more.jpg
  python pe_embed.py cluster --index idx/ --k 40 --out clusters/

Index layout: <kind>_<n>.npy (float16, L2-normalized, 1024-d) + <kind>_<n>.jsonl (one
metadata line per row). Rows are addressed globally in load order (shown by search).
Modality comes from <video>.shots.json (shot_split.py) when present.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vidio  # noqa: E402


# ------------------------------------------------------------------ index io
def next_shard(index, kind):
    index.mkdir(parents=True, exist_ok=True)
    n = len(list(index.glob(f"{kind}_*.npy")))
    return index / f"{kind}_{n:04d}"


def write_shard(index, kind, vecs, metas, model):
    base = next_shard(index, kind)
    np.save(str(base) + ".npy", np.asarray(vecs, np.float16))
    with open(str(base) + ".jsonl", "w") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    man = index / "manifest.json"
    info = json.loads(man.read_text()) if man.exists() else {}
    info.update(model=model, dim=int(np.asarray(vecs).shape[1]))
    man.write_text(json.dumps(info, indent=1))
    return base


def load_index(index, kind):
    vecs, metas = [], []
    for npy in sorted(Path(index).glob(f"{kind}_*.npy")):
        vecs.append(np.load(npy, mmap_mode="r"))
        with open(npy.with_suffix(".jsonl")) as f:
            metas += [json.loads(line) for line in f]
    if not vecs:
        sys.exit(f"no {kind} shards in {index}")
    return np.concatenate(vecs).astype(np.float32), metas


def topk(vecs, q, k, mask=None):
    """Cosine top-k (vectors are normalized). faiss if available, else numpy."""
    s = vecs @ q.astype(np.float32)
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    k = min(k, int(np.isfinite(s).sum()))
    idx = np.argpartition(-s, k - 1)[:k] if k else np.array([], int)
    idx = idx[np.argsort(-s[idx])]
    return idx, s[idx]


# ------------------------------------------------------------------ contact sheet
def contact_sheet(rows, metas, scores, out, cols=5, tw=320):
    import cv2
    by_video = {}
    for r in rows:
        by_video.setdefault(metas[r]["video"], []).append(r)
    thumbs = {}
    for video, rs in by_video.items():
        frames = vidio.read_frames_at(video, [metas[r]["frame"] for r in rs])
        for r in rs:
            fr = frames.get(metas[r]["frame"])
            if fr is None:
                continue
            img = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            H, W = img.shape[:2]
            if "box" in metas[r]:
                x, y, w, h = metas[r]["box"]
                cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)),
                              (0, 255, 255), max(2, W // 400))
            th = int(tw * H / W)
            thumbs[r] = cv2.resize(img, (tw, th))
    if not thumbs:
        print("no thumbnails could be read")
        return
    th = max(t.shape[0] for t in thumbs.values())
    cells = []
    for r, sc in zip(rows, scores):
        if r not in thumbs:
            continue
        t = np.zeros((th + 22, tw, 3), np.uint8)
        t[:thumbs[r].shape[0]] = thumbs[r]
        m = metas[r]
        label = f"#{r} {sc:.3f} {Path(m['video']).stem[:14]} f{m['frame']}"
        cv2.putText(t, label, (4, th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cells.append(t)
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    cv2.imwrite(out, grid)
    print(f"contact sheet -> {out}")


# ------------------------------------------------------------------ commands
def cmd_check(a):
    from pe_core import load
    t0 = time.time()
    pe = load(a.weights)
    print(f"loaded on {pe.device} ({pe.dtype}) in {time.time() - t0:.1f}s, input {pe.size}px")
    if a.image:
        import cv2
        img = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    else:
        info = vidio.probe(a.video)
        idx = int(a.at * info["fps"])
        img = vidio.read_frames_at(a.video, [idx])[idx]
    texts = [t.strip() for t in a.texts.split(",") if t.strip()]
    v, t = pe.embed_images([img]), pe.embed_texts(texts)
    sims = (v.astype(np.float32) @ t.astype(np.float32).T)[0]
    probs = np.exp(100 * sims) / np.exp(100 * sims).sum()
    for s, p, txt in sorted(zip(sims, probs, texts), reverse=True):
        print(f"  {s:+.3f}  p={p:.2f}  {txt}")


def cmd_frames(a):
    from pe_core import MODEL, load
    pe = load(a.weights)
    videos = sorted({v for pat in a.videos for v in glob.glob(pat)})
    for video in videos:
        info, shots = vidio.probe(video), vidio.load_shots(video)
        t0, vecs, metas, batch, bmeta = time.time(), [], [], [], []
        for ts, fr in vidio.iter_frames(video, a.fps, pe.size, pe.size, threads=a.threads):
            frame = int(round(ts * info["fps"]))
            batch.append(fr)
            bmeta.append(dict(video=video, frame=frame, t=round(ts, 3),
                              modality=vidio.modality_at(shots, frame)))
            if len(batch) == a.batch:
                vecs.append(pe.embed_images(batch, a.batch)); metas += bmeta; batch, bmeta = [], []
        if batch:
            vecs.append(pe.embed_images(batch, a.batch)); metas += bmeta
        if metas:
            base = write_shard(Path(a.index), "frames", np.concatenate(vecs), metas, MODEL)
            print(f"{video}: {len(metas)} frames in {time.time() - t0:.0f}s -> {base.name}")


def cmd_tracks(a):
    from pe_core import MODEL, load
    pe = load(a.weights)
    for run in a.runs:
        run = Path(run)
        frames_file = run / "frames.clean.jsonl"
        frames_file = frames_file if frames_file.exists() else run / "frames.jsonl"
        video = json.loads((run / "run.json").read_text())["args"]["video"]
        shots = vidio.load_shots(video)
        per = {}                                     # (cls, gid) -> [(score, frame, box)]
        with open(frames_file) as f:
            for line in f:
                r = json.loads(line)
                cls = r.get("cls")
                names = cls if isinstance(cls, list) else [cls] * len(r["ids"])
                sus = r.get("suspect") or [False] * len(r["ids"])
                for gid, c, p, b, bad in zip(r["ids"], names, r["p"], r["box"], sus):
                    if not bad and b[2] * b[3] > 0:
                        per.setdefault((c, gid), []).append((p, r["f"], b))
        picks = []                                   # best-score frames, spread over the track
        for (c, gid), obs in per.items():
            if len(obs) < a.min_len:
                continue
            obs.sort(key=lambda o: -o[0])
            chosen = []
            for o in obs:
                if all(abs(o[1] - q[1]) >= a.min_gap for q in chosen):
                    chosen.append(o)
                if len(chosen) == a.per_track:
                    break
            picks += [(c, gid, len(obs), o) for o in chosen]
        frames = vidio.read_frames_at(video, [o[1] for *_, o in picks])
        crops, metas = [], []
        for c, gid, n, (p, fidx, (x, y, w, h)) in picks:
            fr = frames.get(fidx)
            if fr is None:
                continue
            H, W = fr.shape[:2]
            mx, my = w * a.margin, h * a.margin
            x0, y0 = max(0, int((x - mx) * W)), max(0, int((y - my) * H))
            x1, y1 = min(W, int((x + w + mx) * W)), min(H, int((y + h + my) * H))
            if x1 - x0 < a.min_px or y1 - y0 < a.min_px:
                continue
            crops.append(fr[y0:y1, x0:x1])
            metas.append(dict(video=video, frame=fidx, gid=gid, cls=c, score=p, track_len=n,
                              box=[x, y, w, h], modality=vidio.modality_at(shots, fidx)))
        if crops:
            base = write_shard(Path(a.index), "tracks", pe.embed_images(crops, a.batch), metas, MODEL)
            print(f"{run}: {len(crops)} crops from {len({(m['cls'], m['gid']) for m in metas})} tracks -> {base.name}")


def cmd_search(a):
    vecs, metas = load_index(a.index, a.kind)
    mask = None
    if a.modality:
        mask = np.array([m.get("modality") == a.modality for m in metas])
    if a.text or a.image:
        from pe_core import load
        pe = load(a.weights)
        if a.text:
            q = pe.embed_texts([a.text])[0]
        else:
            import cv2
            q = pe.embed_images([cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)])[0]
    else:
        q = vecs[a.like]
    rows, scores = topk(vecs, q, a.k, mask)
    for r, s in zip(rows, scores):
        m = metas[r]
        extra = f" {m.get('cls')} id={m.get('gid')}" if a.kind == "tracks" else ""
        print(f"#{r:<7} {s:.3f}  {m['video']}  frame {m['frame']}  t={m.get('t', '')}{extra}  {m.get('modality') or ''}")
    if a.sheet:
        contact_sheet(list(rows), metas, list(scores), a.sheet)


def cmd_cluster(a):
    vecs, metas = load_index(a.index, a.kind)
    rng = np.random.default_rng(0)
    try:
        import faiss
        km = faiss.Kmeans(vecs.shape[1], a.k, niter=25, spherical=True, seed=0)
        km.train(vecs)
        cent = km.centroids
    except ImportError:
        cent = vecs[rng.choice(len(vecs), a.k, replace=False)].copy()
        for _ in range(25):
            lab = np.argmax(vecs @ cent.T, axis=1)
            for j in range(a.k):
                sel = vecs[lab == j]
                if len(sel):
                    c = sel.mean(0)
                    cent[j] = c / max(np.linalg.norm(c), 1e-9)
    sims = vecs @ cent.T
    lab = np.argmax(sims, axis=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = np.bincount(lab, minlength=a.k)
    with open(out / "assignments.jsonl", "w") as f:
        for i, j in enumerate(lab):
            f.write(json.dumps(dict(row=i, cluster=int(j))) + "\n")
    for j in np.argsort(-sizes):
        rows = np.flatnonzero(lab == j)
        if len(rows) == 0:
            continue
        best = rows[np.argsort(-sims[rows, j])][:a.per_cluster]
        contact_sheet(list(best), metas, list(sims[best, j]), str(out / f"cluster_{j:03d}_n{sizes[j]}.jpg"))
    print(f"{a.k} clusters, sizes: {sorted(sizes.tolist(), reverse=True)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", help="open_clip_model.safetensors (default: kit weights/ or $PE_CORE_WEIGHTS)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    c.add_argument("--at", type=float, default=0.0, help="seconds into the video")
    c.add_argument("--texts", default="a person,a car,a thermal infrared image,a color photograph,an empty scene")
    f = sub.add_parser("frames")
    f.add_argument("--videos", nargs="+", required=True, help="files or globs")
    f.add_argument("--index", required=True)
    f.add_argument("--fps", type=float, default=1.0)
    f.add_argument("--batch", type=int, default=64)
    f.add_argument("--threads", type=int, default=4)
    t = sub.add_parser("tracks")
    t.add_argument("--runs", nargs="+", required=True, help="sam31_video.py output dirs")
    t.add_argument("--index", required=True)
    t.add_argument("--per-track", type=int, default=3)
    t.add_argument("--min-len", type=int, default=5, help="skip tracks seen in fewer frames")
    t.add_argument("--min-gap", type=int, default=30, help="frames between crops of one track")
    t.add_argument("--margin", type=float, default=0.15)
    t.add_argument("--min-px", type=int, default=16)
    t.add_argument("--batch", type=int, default=64)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--kind", choices=["frames", "tracks"], default="frames")
    q = s.add_mutually_exclusive_group(required=True)
    q.add_argument("--text")
    q.add_argument("--image")
    q.add_argument("--like", type=int, help="row number from a previous search")
    s.add_argument("--modality", choices=["rgb", "ir", "ir_palette"])
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--sheet", help="write a contact sheet JPG")
    k = sub.add_parser("cluster")
    k.add_argument("--index", required=True)
    k.add_argument("--kind", choices=["frames", "tracks"], default="tracks")
    k.add_argument("--k", type=int, default=40)
    k.add_argument("--per-cluster", type=int, default=15)
    k.add_argument("--out", required=True)
    a = p.parse_args()
    dict(check=cmd_check, frames=cmd_frames, tracks=cmd_tracks, search=cmd_search, cluster=cmd_cluster)[a.cmd](a)


if __name__ == "__main__":
    main()
