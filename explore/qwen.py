"""Describe and embed clips with Qwen servers in the company. Settings, tags and prompts are in conf/qwen.yaml.

    python qwen.py videos=/data/clips               # tag, caption and embed every clip, in segments of about 15 seconds
    python qwen.py ask "Which way do they drive?" frame1.jpg frame2.jpg

Next to flight3.mp4 come flight3.qwen.json and flight3.qwen.npy. Run it again after adding clips or changing the settings:
only clips without a result for these settings are done.
"""
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import requests
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, ValidationError, create_model

CONFIG = Path(__file__).parent / "conf" / "qwen.yaml"
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m4v", ".mpg", ".mpeg"}


class QwenError(RuntimeError):
    """Something a person can fix: the message says what."""


def settings(overrides: list[str] = ()) -> DictConfig:
    return OmegaConf.merge(OmegaConf.load(CONFIG), OmegaConf.from_dotlist(list(overrides)))


def post(server: str, path: str, body: dict, cfg: DictConfig) -> dict:
    """One request to cfg.vlm or cfg.embedder."""
    for key in ("url", "model"):
        if OmegaConf.is_missing(cfg[server], key):
            raise QwenError(f"Fill in {server}.{key} in {CONFIG}")
    url = f"{cfg[server].url.rstrip('/')}/{path}"
    body = {"model": cfg[server].model, **body, **OmegaConf.to_container(cfg[server].extra)}
    retry = requests.adapters.Retry(total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504], allowed_methods=None,
                                    read=0, raise_on_status=False)
    with requests.Session() as session:
        for scheme in ("http://", "https://"):
            session.mount(scheme, requests.adapters.HTTPAdapter(max_retries=retry))
        try:
            answer = session.post(url, json=body, headers={"Authorization": f"Bearer {cfg[server].key}"}, timeout=(10, cfg.timeout))
        except requests.Timeout as error:
            raise QwenError(f"The {server} server at {url} did not answer in time") from error
        except requests.RequestException as error:
            raise QwenError(f"The {server} server at {url} cannot be reached ({type(error).__name__})") from error
    if not answer.ok:
        raise QwenError(f"The {server} server at {url} said {answer.status_code}: {answer.text[:500]}")
    try:
        return answer.json()
    except ValueError as error:
        raise QwenError(f"{url} answered with something other than JSON; is the address right? {answer.text[:200]}") from error


def text(content: str) -> dict:
    return {"type": "text", "text": content}


def jpeg(frame: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]).decode()


def chat(content: list[dict], cfg: DictConfig, **options) -> str:
    choice = post("vlm", "chat/completions", {"messages": [
        {"role": "system", "content": cfg.about}, {"role": "user", "content": content}], **options}, cfg)["choices"][0]
    if choice["finish_reason"] == "length":
        raise QwenError(f"Qwen's answer was cut off; raise vlm.extra.max_tokens. It ended with: {choice['message']['content'][-200:]}")
    return choice["message"]["content"].strip()


def embed(content: list[dict], cfg: DictConfig) -> np.ndarray:
    """One normalized vector for text, frames, or both together."""
    turns = [("system", [text("Represent the user's input.")]), ("user", content), ("assistant", [text("")])]
    answer = post("embedder", "embeddings", {"messages": [{"role": r, "content": c} for r, c in turns]}, cfg)
    vector = np.array(answer["data"][0]["embedding"], np.float32)
    return vector / np.linalg.norm(vector)


def embed_text(query: str) -> np.ndarray:
    """The vector to compare with the rows of the .qwen.npy files; the dot product is the similarity."""
    return embed([text(query)], settings())


def ask(paths: list[str], question: str) -> str:
    """Ask about image files, in the order given."""
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise QwenError(f"{path} is not an image that can be read")
        images.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg(image)}"}})
    return chat([*images, text(question)], settings())


def record(cfg: DictConfig) -> type[BaseModel]:
    """What Qwen has to return for a segment, made from caption, tags and activity in the settings."""
    fields = {name: (Literal[tuple(values)], ...) for name, values in cfg.tags.items()}
    # The limits matter: a server that enforces the format lets a model repeat itself until max_tokens otherwise
    return create_model("Segment", caption=(str, Field(description=cfg.caption, max_length=800)), **fields,
                        activity=(list[Literal[tuple(cfg.activity)]], Field(max_length=4)))


def read(clip: Path, fps: float) -> tuple[list[np.ndarray], list[float], list[str], float]:
    """Frames at about `fps`, when each one is, whether it is rgb or ir as prepare.py found, and the clip's length."""
    about = clip.with_suffix(".json")
    modality = json.loads(about.read_text()).get("modality") if about.exists() else None
    capture = cv2.VideoCapture(str(clip))
    rate = capture.get(cv2.CAP_PROP_FPS)
    if not rate:
        raise QwenError("cannot be read")
    step, number, frames, times, tags = max(1, round(rate / fps)), 0, [], [], []
    while capture.grab():       # in order, because jumping gives wrong frames in some files
        if number % step == 0:
            ok, frame = capture.retrieve()
            if ok:
                frames.append(jpeg(frame))
                times.append(number / rate)
                tags.append(modality[number] if modality else "unsure")
        number += 1
    capture.release()
    if not frames:
        raise QwenError("has no readable frames")
    return frames, times, tags, number / rate


def describe(frames: list[str], times: list[float], modality: str, cfg: DictConfig) -> tuple[dict, np.ndarray]:
    """Qwen's record for one segment, and one vector for its frames and caption together."""
    content = []
    for frame, time in zip(frames, times):
        content += [text(f"{time - times[0]:.0f} s:"), {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame}"}}]
    kind = {"rgb": "a color camera", "ir": "an infrared camera", "mixed": "a color camera and an infrared camera in turn"}.get(modality)
    content.append(text(f"These are frames of one video{f' from {kind}' if kind else ''}, in order. Describe it."))
    schema = record(cfg)
    answer = chat(content, cfg, response_format={"type": "json_schema", "json_schema": {
        "name": "segment", "schema": schema.model_json_schema(), "strict": True}})
    try:
        found = schema.model_validate_json(answer).model_dump()
    except ValidationError as error:
        raise QwenError(f"Qwen did not keep to the format, does its server support json_schema? It said: {answer[:300]}") from error
    found["activity"] = list(dict.fromkeys(found["activity"]))
    some = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, cfg.embed_frames).round().astype(int))]
    video = {"type": "video_url", "video_url": {"url": f"data:video/jpeg;base64,{','.join(some)}"}}
    return found, embed([video, text(found["caption"])], cfg)


def segment_clip(clip: Path, cfg: DictConfig, pool: ThreadPoolExecutor) -> str:
    """Write the two result files of a clip. Returns what happened, for the progress line."""
    out, vectors = clip.with_suffix(".qwen.json"), clip.with_suffix(".qwen.npy")
    made_with = {k: v for k, v in OmegaConf.to_container(cfg).items() if k not in ("videos", "workers", "timeout", "vlm", "embedder")}
    made_with |= {"vlm": cfg.vlm.model, "embedder": cfg.embedder.model}
    if out.exists() and vectors.exists() and json.loads(out.read_text()).get("settings") == made_with:
        return "kept"

    frames, times, tags, length = read(clip, cfg.fps)
    pieces = np.array_split(np.arange(len(frames)), max(1, round(length / cfg.seconds)))
    pieces = [p for p in pieces if len(p)]
    kinds = [tags[p[0]] if len({tags[i] for i in p}) == 1 else "mixed" for p in pieces]
    done = list(pool.map(lambda p, kind: describe([frames[i] for i in p], [times[i] for i in p], kind, cfg), pieces, kinds))
    starts = [times[p[0]] for p in pieces]
    segments = [{"start": round(start, 2), "end": round(end, 2), "caption": found.pop("caption"),
                 "tags": {**found, "modality": kind}}
                for (found, _), start, end, kind in zip(done, starts, [*starts[1:], length], kinds)]
    summary = segments[0]["caption"]
    if len(segments) > 1:
        lines = [f"{s['start']:.0f}-{s['end']:.0f} s: {s['caption']} {json.dumps(s['tags'])}" for s in segments]
        summary = chat([text("\n".join([*lines, "", cfg.summary]))], cfg)

    np.save(vectors, np.stack([vector for _, vector in done]))
    part = out.with_name(f".{out.name}.part")       # last and in one step: a .qwen.json means the clip is complete
    part.write_text(json.dumps({"version": 1, "segments": segments, "summary": summary, "embedding_model": cfg.embedder.model,
                                "settings": made_with}, indent=1, ensure_ascii=False))
    part.rename(out)
    return f"{len(segments)} segments"


def main() -> None:
    if sys.argv[1:2] == ["ask"]:
        print(ask(sys.argv[3:], sys.argv[2]))
        return
    cfg = settings(sys.argv[1:])
    if OmegaConf.is_missing(cfg, "videos"):
        raise QwenError("Say which clips: python qwen.py videos=/data/clips")
    root = Path(cfg.videos)
    clips = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_TYPES and p.name[0] != ".")
    if not clips:
        raise QwenError(f"No videos in {root}")
    embed([text("test")], cfg)          # a wrong address should stop here, not once per clip
    chat([text("Say ok.")], cfg)
    failed = 0
    with ThreadPoolExecutor(cfg.workers) as pool:
        for i, clip in enumerate(clips, 1):
            try:
                result = segment_clip(clip, cfg, pool)
            except QwenError as error:
                failed += 1
                result = f"FAILED: {error}"
            print(f"[{i}/{len(clips)}] {clip.name}: {result}", flush=True)
    if failed:
        sys.exit(f"{failed} of {len(clips)} clips failed; run the same command again to retry only those")


if __name__ == "__main__":
    try:
        main()
    except QwenError as error:
        sys.exit(str(error))
