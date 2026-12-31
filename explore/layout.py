"""What the FiftyOne App shows first: which sidebar groups are open, which boxes are switched on, and in what color."""
from itertools import cycle

import fiftyone as fo

COLORS = ["#00e5ff", "#ff9100", "#ff40ff", "#76ff03", "#ffea00", "#ff1744"]     # one per model; readable on gray IR


def remember(dataset: fo.Dataset, **values) -> None:
    """Save values in dataset.info. FiftyOne does not notice changes inside the old dict, so it gets a new one."""
    dataset.info = {**dataset.info, **values}
    dataset.save()


def tidy(dataset: fo.Dataset, groups: dict[str, list[str]], shown: list[str], colors: dict[str, str] | None = None) -> None:
    """Put the fields you use in open sidebar groups, in this order, and everything else in a closed one called "more"."""
    dataset.add_dynamic_sample_fields()         # makes attributes of labels, such as Qwen's tags, filters in the sidebar
    fields = [*dataset.get_field_schema(), *(f"frames.{f}" for f in dataset.get_frame_field_schema() or {})]
    groups = {name: [f for f in paths if f in fields] for name, paths in groups.items()}
    named = {f for paths in groups.values() for f in paths}
    rest = [f for f in fields if f not in named and f not in ("metadata", "tags")]
    sidebar = [fo.SidebarGroupDocument(name=name, paths=paths, expanded=True) for name, paths in groups.items() if paths]
    sidebar += [fo.SidebarGroupDocument(name="tags", paths=["tags"], expanded=False),
                fo.SidebarGroupDocument(name="metadata", paths=[], expanded=False),
                fo.SidebarGroupDocument(name="more", paths=rest, expanded=False)]
    dataset.app_config.sidebar_groups = sidebar
    dataset.app_config.active_fields = fo.ActiveFields(paths=[f for f in shown if f in fields])
    if colors:
        dataset.app_config.color_scheme = fo.ColorScheme(color_by="field", fields=[
            {"path": path, "fieldColor": color} for path, color in colors.items()])
    dataset.save()
    add_workspace(dataset, "look", {"Look": "look"}, 0.72)


def add_workspace(dataset: fo.Dataset, name: str, panels: dict[str, str], share: float) -> None:
    """A layout for the menu at the top right: the grid, and beside it these panels (as {title: type}), with the grid at `share`."""
    grid, beside = fo.Panel(type="Samples", pinned=True), [fo.Panel(type=kind) for kind in panels.values()]
    dataset.save_workspace(name, fo.Space(orientation="horizontal", sizes=[share, 1 - share], children=[
        fo.Space(children=[grid], active_child=grid.component_id),
        fo.Space(children=beside, active_child=beside[0].component_id)]), description=", ".join(panels), overwrite=True)


def color_per_model(names: list[str]) -> dict[str, str]:
    return dict(zip(names, cycle(COLORS)))


def save_views(dataset: fo.Dataset, views: dict[str, tuple[fo.DatasetView, str]]) -> None:
    """Save {name: (view, description)}. A view without any image is left out, and removed if an earlier run made it."""
    for name, (view, description) in views.items():
        if len(view):
            dataset.save_view(name, view, description=description, overwrite=True)
        elif dataset.has_saved_view(name):
            dataset.delete_saved_view(name)
