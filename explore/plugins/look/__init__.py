"""The "Look" panel and the two Qwen buttons in FiftyOne. What they show comes from looks.py; Qwen is asked by qwen.py."""
import sys
import tempfile
from pathlib import Path

import cv2
import fiftyone.operators as foo
import fiftyone.operators.types as types
import numpy as np
from fiftyone import ViewField as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import qwen
from looks import FINETUNE_LOOKS, clip_view, finetune_view, frame_view

SHOW = {
    "clips": {"clips": "Whole clips", "pieces": "Pieces of clips", "camera": "Infrared and color stretches", "switches": "Camera switches"},
    "frames": {"clips": "Frames by clip", "random": "Random frames", "disagree": "Models disagree most"},
    "finetunes": {key: name.capitalize() for key, (name, _) in FINETUNE_LOOKS.items()}}
CAMERA = {"all": "Infrared and color", "ir": "Only infrared", "rgb": "Only color"}
FIRST = {"order": "In order", "disagree": "Models disagree most", "objects": "Most boxes"}


def kind(ctx) -> str | None:
    return ctx.dataset.info.get("kind") if ctx.dataset is not None else None


def start(ctx) -> dict:
    """The confidences before a slider is moved: each finetune's best cut, or the same for all."""
    info = ctx.dataset.info
    return dict(info.get("cuts") or dict.fromkeys(info["models"], info["start_conf"]))


class Look(foo.Panel):
    @property
    def config(self):
        return foo.PanelConfig(name="look", label="Look", icon="visibility", surfaces="grid",
                               help_markdown="Move a slider to hide less sure boxes. The menus choose what the grid shows.")

    def on_load(self, ctx):
        if kind(ctx) not in SHOW:
            return
        sure = start(ctx)
        ctx.panel.state.set({"for": ctx.dataset.name, "show": next(iter(SHOW[kind(ctx)])), "camera": "all", "first": "order", "size": "all",
                             "run": next(iter(sure)), "sure": sure, "every": round(sum(sure.values()) / len(sure), 2)})

        if not ctx.view._stages:            # nothing chosen yet, such as a saved view: hide the weak boxes
            self.refresh(ctx)

    on_change_dataset = on_load

    def refresh(self, ctx):
        state = ctx.panel.state
        sure = {name: (state.get("sure") or {}).get(name, value) for name, value in start(ctx).items()}
        show, camera = state.get("show"), state.get("camera")
        if kind(ctx) == "clips":
            view = clip_view(ctx.dataset, sure, show, camera, state.get("first"))
        elif kind(ctx) == "frames":
            view = frame_view(ctx.dataset, sure, show, camera)
        else:
            view = finetune_view(ctx.dataset, sure, show, state.get("run"), camera, state.get("size"))
        ctx.ops.set_view(view=view)

    def change_what(self, ctx):
        """Another kind of view or another run: also switch on the labels that belong to it."""
        if kind(ctx) == "clips":
            part = {"clips": "camera"}.get(ctx.panel.state.get("show"), ctx.panel.state.get("show"))
            ctx.ops.set_active_fields([*(f"frames.{name}" for name in start(ctx)), "clip", part])
        elif kind(ctx) == "finetunes":
            ctx.ops.set_active_fields(["labels", ctx.panel.state.get("run"), "modality"])
        self.refresh(ctx)

    def move_every(self, ctx):
        ctx.panel.state.set("sure", dict.fromkeys(start(ctx), ctx.params["value"]))
        self.refresh(ctx)

    def reset(self, ctx):
        self.on_load(ctx)
        ctx.ops.clear_sidebar_filters()
        self.refresh(ctx)

    def render(self, ctx):
        panel = types.Object()
        if kind(ctx) not in SHOW:
            panel.md("This dataset was not made by `explore.py` or `finetunes.py`, so there is nothing to choose here.")
            return types.Property(panel)
        state, names = ctx.panel.state, list(start(ctx))

        def menu(name: str, label: str, choices: dict[str, str], then=self.refresh) -> None:
            options = types.DropdownView()
            for value, text in choices.items():
                options.add_choice(value, label=text)
            panel.enum(name, options.values(), label=label, view=options, on_change=then)

        menu("show", "Show", SHOW[kind(ctx)], self.change_what)
        if kind(ctx) == "finetunes":
            menu("run", "Of run", {n: n for n in names}, self.change_what)
            sizes = sorted(s for s in ctx.dataset.distinct("labels.detections.size") if s)
            menu("size", "Object size", {"all": "All sizes", **{s: s[2:] for s in sizes}})
        if kind(ctx) == "clips" and state.get("show") in ("clips", "pieces"):
            menu("first", "First", FIRST)
        menu("camera", "Camera", CAMERA)
        slider = {"min": 0.05, "max": 0.95, "view": types.SliderView()}
        panel.md("**Hide boxes less sure than**", name="sure_title")
        panel.float("every", label="All models", on_change=self.move_every, **slider)
        if kind(ctx) == "finetunes":
            panel.md(ctx.dataset.info["table"])
        each = types.Object()
        for name in names:
            each.float(name, label=name, on_change=self.refresh, **slider)
        panel.define_property("sure", each, label="One by one")
        panel.btn("reset", label="Start again", on_click=self.reset)
        return types.Property(panel)


def described(ctx) -> bool:
    return kind(ctx) == "clips" and ctx.dataset.get_field("pieces.detections.row") is not None


class SearchPieces(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(name="search_pieces", label="Search clips with a sentence (Qwen)", icon="search", dynamic=True)

    def resolve_placement(self, ctx):
        return types.Placement(types.Places.SAMPLES_GRID_ACTIONS, types.Button(label=self.config.label, icon="search", prompt=True))

    def resolve_input(self, ctx):
        inputs = types.Object()
        if described(ctx):
            inputs.str("text", label="What are you looking for?", required=True)
            inputs.int("most", label="How many pieces", default=12, min=1)
        else:
            inputs.message("none", "No clip has Qwen's description yet. Run qwen.py on the clips, then explore.py again.").invalid = True
        return types.Property(inputs, view=types.View(label="Search clips"))

    def execute(self, ctx):
        try:
            wanted = qwen.embed_text(ctx.params["text"])
        except qwen.QwenError as error:
            raise ValueError(str(error)) from None
        dataset, scores = ctx.dataset, []
        for path, rows in zip(dataset.values("filepath"), dataset.values("pieces.detections.row")):
            vectors = Path(path).with_suffix(".qwen.npy")
            known = np.load(vectors) @ wanted if vectors.exists() else []
            scores.append([float(known[r]) if r is not None and r < len(known) else None for r in rows or []])
        dataset.set_values("pieces.detections.match", scores)
        view = dataset.filter_labels("pieces", F("match") != None).to_clips("pieces", other_fields=["clip"])  # noqa: E711
        view = view.sort_by("pieces.match", reverse=True).limit(ctx.params["most"])
        for name, sure in start(ctx).items():
            view = view.filter_labels(f"frames.{name}", F("confidence") >= sure, only_matches=False)
        ctx.ops.set_active_fields([*(f"frames.{name}" for name in start(ctx)), "clip", "pieces"])
        ctx.ops.set_view(view=view)


def pictures(sample, folder: Path, most: int = 8) -> list[str]:
    """An image as it is; from a video or a piece of one, frames spread evenly."""
    if sample.media_type != "video":
        return [sample.filepath]
    first, last = getattr(sample, "support", None) or (1, sample.metadata.total_frame_count)
    wanted = set(np.linspace(first, last, min(most, last - first + 1)).round().astype(int).tolist())
    capture, paths, number = cv2.VideoCapture(sample.filepath), [], 0
    while number < last and capture.grab():
        number += 1
        if number in wanted:
            paths.append(str(folder / f"{number:06d}.jpg"))
            cv2.imwrite(paths[-1], capture.retrieve()[1])
    capture.release()
    return paths


class AskQwen(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(name="ask_qwen", label="Ask Qwen about what is selected", icon="chat", dynamic=True)

    def resolve_placement(self, ctx):
        return types.Placement(types.Places.SAMPLES_GRID_ACTIONS, types.Button(label=self.config.label, icon="chat", prompt=True))

    def resolve_input(self, ctx):
        inputs = types.Object()
        if ctx.selected or ctx.current_sample:
            inputs.str("question", label="Question", required=True, view=types.TextFieldView(multiline=True))
        else:
            inputs.message("none", "Select one or a few tiles first (the box in a tile's corner), or open one.").invalid = True
        return types.Property(inputs, view=types.View(label="Ask Qwen"))

    def execute(self, ctx):
        answers = []
        for number in (ctx.selected or [ctx.current_sample])[:8]:
            sample = ctx.view[number]
            with tempfile.TemporaryDirectory() as folder:
                try:
                    answer = qwen.ask(pictures(sample, Path(folder)), ctx.params["question"])
                except qwen.QwenError as error:
                    raise ValueError(str(error)) from None
            answers.append(f"**{sample['clip'] if sample.has_field('clip') else Path(sample.filepath).stem}**: {answer}")
        return {"answers": "\n\n".join(answers)}

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.md(ctx.results["answers"], name="text")
        return types.Property(outputs, view=types.View(label=ctx.params["question"]))


def register(plugin):
    plugin.register(Look)
    plugin.register(SearchPieces)
    plugin.register(AskQwen)
