# Adapting and distilling SAM 3.1: summary of the survey

Full survey (living doc, some sections still being written):
[Adapting and distilling SAM 3.1 for drone, thermal, night and low-res video](https://claude.ai/artifact/ACoLD3geCY5vmzbvyCERZW).

## Bottom line (from the survey)

Keep SAM 3.1 as the teacher and auto-labeler on the H100, adapt it with small in-domain fine-tunes (LoRA or adapters,
plus negative prompts), scale labels with filtered SAM 3.1 pseudo-labels, then distill into an Apache-2.0 SAM 2-family
student (EfficientTAM or EdgeTAM). Use EfficientSAM3 only if the student must keep text prompts.

There is no public mask-level benchmark for thermal, night or drone **video**: label your own eval set first (a few
hundred frames per domain). Every later stage is judged against it.

## How this repo maps to that recommendation

| stage | in this repo |
|---|---|
| label (eval set, review) | `labeler/` web labeler on the pod's SAM 3.1; **Import pseudo-labels** loads a pipeline run for correction |
| pseudo-label at scale | `pipeline/shot_split.py` → `pipeline/sam31_video.py --shots` → `clean_frames.py` |
| filter / measure | `pipeline/eval_pseudo.py` against the locked eval set |
| adapt the teacher | `pipeline/sam3_ft_prep.py` → Meta's `sam3.train.train` (full FT of the image detector; LoRA is not in Meta's code) → `merge_detector_ckpt.py` |
| distill | `pipeline/export_yolo.py` (box student). A mask student (EfficientTAM/EdgeTAM) needs its own training repo, not included |
| mine / search | `pipeline/pe_embed.py` (PE-Core-L-14-336, Apache-2.0) |

## License red flags (from the survey)

| item | issue | what to do |
|---|---|---|
| SAM 3 / 3.1 weights and code | SAM License: commercial use allowed, but bars ITAR-controlled, military/warfare, espionage and weapons uses. Weights gated on Hugging Face | Legal sign-off before defense-adjacent use (anti-UAV, drone surveillance). Fine-tunes and students derived from SAM 3 inherit these terms |
| SA-1B dataset | research-only, non-commercial (MobileSAM, EdgeSAM, EfficientSAM3 stage 1 distill on it) | for a commercial student distill on SA-V (CC BY 4.0) plus your own frames |
| EdgeSAM | S-Lab License 1.0, non-commercial | recipe as reference only |
| X-AnyLabeling | GPL-3.0 | fine internally; copyleft applies only on redistribution of modified code |
| Ultralytics YOLO | AGPL-3.0 | internal experiments fine; a shipped student needs legal review or an Apache-2.0 detector |
| aerial / thermal benchmarks | DOTA/iSAID, UAVid, FLIR ADAS, LLVIP, MMAUD, parts of SA-Co/VEval are non-commercial; VisDrone states no license | evaluation/research only after legal review |
