"""Run sam31_video.py main() on CPU with random weights (plumbing check only)."""
import sys

import torch

sys.path.insert(0, __import__("os").environ.get("CLI_DIR", __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import cpu_shim  # noqa: E402

cpu_shim.install()
import sam3.model_builder as mb  # noqa: E402

mb.download_ckpt_from_hf = lambda *a, **k: None
import sam3.model.sam3_multiplex_tracking, sam3.model.video_tracking_multiplex_demo  # noqa
import sam3.model.io_utils, sam3.model.sam3_base_predictor, sam3.visualization_utils  # noqa
import sam31_multitext  # noqa
import sam31_video as cli  # noqa: E402

cpu_shim.proxy_sam3_modules()
torch.autocast("cpu", dtype=torch.bfloat16).__enter__()
_build = mb.build_sam3_multiplex_video_predictor


def build(**kw):
    pred = _build(**kw)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in pred.model.named_parameters():
            if p.dim() > 1:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    m = pred.model
    m.score_threshold_detection, m.new_det_thresh = 0.01, 0.01
    m.suppress_det_close_to_boundary = False
    m.hotstart_delay = m.hotstart_unmatch_thresh = m.hotstart_dup_thresh = 0
    return pred


import sam3.model_builder  # noqa: E402

sam3.model_builder.build_sam3_multiplex_video_predictor = build
sys.modules["sam3.model_builder"].build_sam3_multiplex_video_predictor = build
sys.argv = ["sam31_video.py"] + sys.argv[1:]
cli.main()
