"""qwen.py against a stand-in server that checks what it is sent and answers with canned text."""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import qwen  # noqa: E402


@pytest.fixture
def server(monkeypatch):
    seen, state = [], {"record": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path == "/v1/embeddings":
                answer = {"data": [{"embedding": [3.0, 4.0]}]}
            else:
                record = state["record"] or {"caption": "A car drives.", "scene": "road", "time": "day", "view": "oblique",
                                             "camera": "still", "quality": "good", "sure": "yes", "activity": ["driving"]}
                content = json.dumps(record) if "response_format" in body else "All quiet."
                answer = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}/v1"
    servers = [f"vlm.url={url}", "vlm.model=vlm", f"embedder.url={url}", "embedder.model=emb"]
    real = qwen.settings
    monkeypatch.setattr(qwen, "settings", lambda overrides=(): real([*servers, *overrides]))
    yield seen, state
    http.shutdown()


@pytest.fixture
def clip(tmp_path):
    """40 seconds at 10 fps, RGB for the first 25."""
    path = tmp_path / "flight.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(400):
        writer.write(np.full((48, 64, 3), i % 255, np.uint8))
    writer.release()
    path.with_suffix(".json").write_text(json.dumps({"modality": ["rgb"] * 250 + ["ir"] * 150}))
    return path


def test_segments_cover_the_clip_and_are_kept(server, clip):
    seen, _ = server
    cfg = qwen.settings()
    with ThreadPoolExecutor(4) as pool:
        assert qwen.segment_clip(clip, cfg, pool) == "3 segments"
        result = json.loads(clip.with_suffix(".qwen.json").read_text())
        segments = result["segments"]
        assert [s["start"] for s in segments[1:]] == [s["end"] for s in segments[:-1]]
        assert (segments[0]["start"], segments[-1]["end"]) == (0, 40)
        assert [s["tags"]["modality"] for s in segments] == ["rgb", "mixed", "ir"]
        assert segments[0]["tags"]["activity"] == ["driving"]
        assert result["summary"] == "All quiet."
        np.testing.assert_allclose(np.load(clip.with_suffix(".qwen.npy")), [[0.6, 0.8]] * 3, rtol=1e-6)

        video = [c for path, body in seen if path == "/v1/embeddings" for c in body["messages"][1]["content"] if c["type"] == "video_url"]
        assert [len(v["video_url"]["url"].split(",")) - 1 for v in video] == [cfg.embed_frames] * 3

        calls = len(seen)
        assert qwen.segment_clip(clip, cfg, pool) == "kept" and len(seen) == calls
        assert qwen.segment_clip(clip, qwen.settings(["seconds=20"]), pool) == "2 segments"     # other settings: made again


def test_answer_outside_the_lists_fails_and_leaves_no_file(server, clip):
    server[1]["record"] = {"caption": "?", "scene": "moon"}
    with ThreadPoolExecutor(1) as pool, pytest.raises(qwen.QwenError, match="json_schema"):
        qwen.segment_clip(clip, qwen.settings(), pool)
    assert not clip.with_suffix(".qwen.json").exists()


def test_functions_for_the_app(server, tmp_path):
    np.testing.assert_allclose(qwen.embed_text("trucks"), [0.6, 0.8], rtol=1e-6)
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    assert qwen.ask([tmp_path / "a.jpg"], "What is this?") == "All quiet."
    with pytest.raises(qwen.QwenError, match="not an image"):
        qwen.ask([tmp_path / "none.jpg"], "What is this?")


def test_missing_address_is_named():
    with pytest.raises(qwen.QwenError, match="embedder.url"):
        qwen.embed_text("trucks")
