# Licenses

| component | where | license |
|---|---|---|
| VideoSegLabeling @ df4de7f (patched + translated to English, see build/patch_w1.py, build/translate_w1.py) | primary/vsl | Apache-2.0 (`primary/vsl/LICENSE`, `THIRD_PARTY_NOTICES.md`) |
| frontend deps bundled in dist/ (React, axios, zustand, lucide-react) | primary/vsl/frontend/dist | MIT / ISC |
| fastapi, starlette, pydantic, uvicorn, h11, anyio, click, idna, aiofiles, python-multipart, … | package index (`pyproject.toml`) | MIT / BSD / Apache-2.0 |
| KasmVNC 1.5.2 (Xkasmvnc; one path string patched: /usr/bin → /tmp/kxb) | fallback/kasm-prefix | GPL-2.0 (`usr/share/doc/kasmvncserver/copyright`) |
| openbox, X11/xcb libraries, xkbcomp, xkb-data, DejaVu fonts, cairo/pango/glib/librsvg/icu | fallback/kasm-prefix | GPL-2.0 / MIT-X11 / LGPL / Unicode / Bitstream Vera (per-package `copyright` in Ubuntu 24.04 sources) |
| X-AnyLabeling v4.3.4 (not in this kit; used from xal_bundle) | — | GPL-3.0-only |
| X-AnyLabeling-Server v0.0.15 (not in this kit; used from xal_bundle) | — | AGPL-3.0 |
| SAM 3.1 code + checkpoint (not in this kit; pod's own) | — | SAM License |
| torchcodec + FFmpeg (not in this kit; used from the SAM venv / pod if present, for on-demand frame decoding) | — | BSD-3-Clause (torchcodec); FFmpeg LGPL-2.1+ or GPL depending on the pod's build |

Excluded: anything non-commercial-only (e.g. Lableit); Welding_sam3 (no license).
GPL sources: KasmVNC https://github.com/kasmtech/KasmVNC/tree/v1.5.2 ; Ubuntu packages listed in `fallback/PACKAGES.txt` (apt-get source).
