# DECISION

**Primary: VideoSegLabeling (web).  Fallback: X-AnyLabeling on KasmVNC.**

| | web labeler (primary) | XAL + KasmVNC (fallback) | XAL + Qt-VNC (old) |
|---|---|---|---|
| frame step at 20 Mbit | 0 ms prefetched (285 kB) | ~0.3 s | ~2.9 s |
| pan/zoom | local 60 fps | 7–30 fps, link-bound | ~0.4 fps |
| tunnel sensitivity | low | medium | extreme |
| prompts | point, box, text, multi-object | point, text (XAL plugin) | same |
| propagation | forward / backward / both, fix mid-video | forward only | same |
| UI maturity | young (0★, Nov 2026), translated to English by the kit | mature, familiar | same |
| export | COCO-video JSON, mask PNGs, project JSON | YOLO, COCO, MOT, … + xal_to_frames.py | same |
| kit cost | 0.7 MB code + 3.6 MB wheels, no native libs, no root | 74 MB user-space prefix (KasmVNC, openbox, X libs), no root | — |
| per annotator | browser tab, shared model | ~0.3 GB RAM + 1 display each | same |
| license | Apache-2.0 | KasmVNC GPL-2.0, XAL GPL-3.0 | — |

Why not the default rule (XAL-transport primary if ≥25 fps and <200 ms): at a 20 Mbit tunnel KasmVNC
lands at ~0.3 s per step and <25 fps; only the pod tunnel number can change that. If the pod run shows
≥ 60 Mbit/s, the fallback becomes a fine primary for people who prefer XAL.

Dropped for now: Xpra (needs GTK/PyGObject stack without root), Selkies (WebRTC/TURN or a large
GStreamer stack), Welding_sam3 (no license), lhao0301/sam3 app (in-memory only, no persistence).
