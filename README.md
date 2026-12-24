# sam31-utils

Browser-based video labeling on top of **SAM 3.1**, packaged as an offline kit for a GPU pod that has no internet,
no root and only a narrow tunnel to the annotator's PC (built for Run:ai; works on any Linux box with the SAM 3.1 venv).

- **Primary:** a web labeler (fork of [VideoSegLabeling](https://github.com/Alioth5670/VideoSegLabeling), Apache-2.0)
  running next to the pod's SAM 3.1. The browser only sends prompts and shows frames; videos stay on the pod.
- **Fallback:** X-AnyLabeling on KasmVNC (user-space prefix, no root).

## Layout

| path | what |
|---|---|
| `labeler/` | the patched web labeler source: `backend/` (FastAPI) and `frontend/` (React/Vite). See `labeler/UPSTREAM.txt` |
| `kit/` | the offline kit: install/start/stop/smoke-test scripts, env files (fish + sh), docs, `pyproject.toml` + `uv.lock` |
| `kit/build/` | how the kit is built: upstream patch + translation scripts, `.patch` files vs upstream, shard tools, deb resolver |
| `kit/bench/` | `linkemu.py`, a bandwidth/RTT link emulator used for the tunnel benchmarks (`kit/BENCH.md`) |
| `tools/` | `assemble_kit.sh` (repo → transferable kit), `make_delta.sh` (one-file update for kits already on the pod) |

## Use on the pod

Read [`kit/README_POD.md`](kit/README_POD.md): install once, `bash scripts/start_primary.sh`, open the page through a
port-forward or a Run:ai tool, **Add from pod**, prompt, Propagate, Export. Problems: [`kit/TROUBLESHOOTING.md`](kit/TROUBLESHOOTING.md).
Why this design: [`kit/DECISION.md`](kit/DECISION.md), measurements: [`kit/BENCH.md`](kit/BENCH.md).

Labeler highlights:

- **Add from pod.** Videos and frame folders on the pod filesystem are decoded in the background; nothing is uploaded.
- **Click-first.** Left click adds to the current object, right click makes a new one, Shift+click cuts away, the wheel switches objects. Text or a box finds every instance.
- **Propagation.** Forward, backward or both. Only missing or out-of-date frames are tracked; stop and continue at any time.
- **Timeline per object.** Shows what is tracked, what a later click made out of date, and the frames you clicked on.
- **Export.** COCO-video, mask PNGs or project JSON, saved on the pod and downloadable.
- **Video status.** To do / In progress / Done per clip, labelled-frame counts, progress per project.
- **Keyboard shortcuts.** Press `?` in the app.
- **SAM 3.1 multiplex fix.** Without it, masks on frames the tracker had not cached yet were dropped (`labeler/backend/app/services/sam_state.py`).

## Build a transfer (online PC)

```bash
WHEELHOUSE=/path/to/wheelhouse FALLBACK_PREFIX=/path/to/kasm-prefix bash tools/assemble_kit.sh out/label_ui_kit
bash out/label_ui_kit/build/make_shards.sh out/label_ui_kit out/shards 50        # full transfer (base64 shards)
bash tools/make_delta.sh out/label_ui_kit out/apply_delta.sh v5 <earlier kit dirs>   # small update transfer
```

The Python wheelhouse and the KasmVNC prefix are binaries and are not in git; `kit/build/BUILD.md` shows how to
produce them. The SAM 3.1 code and checkpoint are not part of this repo: the kit uses the pod's existing SAM 3.1 venv
and never modifies it.

## Licenses

`labeler/` is Apache-2.0 (upstream `LICENSE` and `THIRD_PARTY_NOTICES.md` kept). Third-party components of the kit and
their licenses are listed in [`kit/LICENSES.md`](kit/LICENSES.md); non-commercial components are excluded.
