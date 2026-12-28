"""Is the installed sam3 the one the labeler was written for? Reads its files; imports neither sam3 nor torch.

The labeler calls and replaces private parts of sam3 (sam_patches.py, sam_tracker.py). Another sam3 can break them with an
error deep inside a run, or give wrong masks without any error. The version number does not help: it is 0.1.0 for every
commit. So the files that matter are compared with those of the commit the labeler was tested with.
"""
import ast
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

TESTED_COMMIT = '31cb7e6'  # github.com/facebookresearch/sam3, 2026-11-17
# start of the sha256 of each file, line endings as LF. After testing another commit (kit/scripts/gpu_test.sh), take the
# new values from:  python -m app.services.sam_check
TESTED_FILES = {
    'model_builder.py': '60cef72b1f7e4a21',
    'model/io_utils.py': '8bf0d036bc616a24',
    'model/multiplex_utils.py': 'ab182bac28542cec',
    'model/sam3_base_predictor.py': '56e044259b5f494e',
    'model/sam3_multiplex_base.py': 'c637bd4b11bd9ab4',
    'model/sam3_multiplex_tracking.py': '65e1cea27ee243da',
    'model/sam3_multiplex_video_predictor.py': '15abe64bff63c95b',
    'model/sam3_video_base.py': 'c4ac6656cce41ccf',
    'model/sam3_video_inference.py': 'a502cd76a845292a',
    'model/sam3_video_predictor.py': '9714ac8adbce442b',
    'model/video_tracking_multiplex.py': 'f8895d64aec6823e',
    'model/video_tracking_multiplex_demo.py': 'd57ac540b400d5cb',
    'model/vl_combiner.py': '59377a3147bf7751',
}
# what the labeler calls or replaces: file -> class ('' for the module itself) -> names
NEEDED = {
    'model_builder.py': {'': ['build_sam3_predictor']},
    'model/multiplex_utils.py': {'MultiplexState': ['mux', 'demux'], 'MultiplexController': ['get_state']},
    'model/sam3_base_predictor.py': {'Sam3BasePredictor': ['handle_request', 'handle_stream_request']},
    'model/sam3_multiplex_tracking.py': {
        '': ['load_resource_as_video_frames'],
        'Sam3MultiplexTracking': ['_build_sam2_output'],
        'Sam3MultiplexTrackingWithInteractivity': ['init_state', 'fetch_and_process_single_frame_results', 'add_action_history']},
    'model/video_tracking_multiplex.py': {
        'VideoTrackingMultiplex': ['_forward_sam_heads', '_get_interactive_pix_mem', '_prepare_backbone_features']},
    'model/video_tracking_multiplex_demo.py': {
        'VideoTrackingMultiplexDemo': ['add_new_masks', 'propagate_in_video_preflight', '_clear_non_cond_mem_around_input'],
        'Sam3VideoTrackingMultiplexDemo': ['init_state', 'propagate_in_video']},
    'model/vl_combiner.py': {'SAM3VLBackboneTri': ['forward_image']},
}


class Sam3VersionError(RuntimeError):
    pass


def find_sam3(repo: Path | None = None) -> Path:
    """The sam3 package that `import sam3` would load, with SAM_REPO_PATH first as in SAMService."""
    if repo and (Path(repo) / 'sam3' / '__init__.py').is_file():
        return Path(repo) / 'sam3'
    spec = importlib.util.find_spec('sam3')
    if spec is None or not spec.submodule_search_locations:
        raise Sam3VersionError(f'sam3 is not installed for {sys.executable}. Run scripts/install.sh from the SAM 3.1 project, or set SAM_VENV and run it again.')
    return Path(list(spec.submodule_search_locations)[0])


def fingerprints(package: Path) -> dict[str, str | None]:
    found = {}
    for name in TESTED_FILES:
        path = package / name
        found[name] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()[:16] if path.is_file() else None
    return found


def missing_names(package: Path) -> list[str]:
    missing = []
    for name, owners in NEEDED.items():
        path = package / name
        if not path.is_file():
            missing.append(name)
            continue
        module = ast.parse(path.read_text(encoding='utf-8'))
        bodies = {'': module.body, **{node.name: node.body for node in module.body if isinstance(node, ast.ClassDef)}}
        for owner, names in owners.items():
            defined = set()
            for node in bodies.get(owner, []):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.ImportFrom):
                    defined.update(alias.asname or alias.name for alias in node.names)
            missing += [f'{owner}.{wanted}'.lstrip('.') for wanted in names if wanted not in defined]
    return missing


def check_sam3(repo: Path | None = None) -> str:
    """Raises Sam3VersionError unless the installed sam3 is the tested one. Returns a line for the log."""
    package = find_sam3(repo)
    found = fingerprints(package)
    changed = [name for name, value in found.items() if value != TESTED_FILES[name]]
    if not changed:
        return f'sam3 {TESTED_COMMIT} at {package}: the version the labeler was tested with'
    problem = f'The sam3 at {package} is not the one the labeler was tested with (commit {TESTED_COMMIT}). Different: {", ".join(changed)}.'
    missing = missing_names(package)
    if missing:
        raise Sam3VersionError(f'{problem} It lacks what the labeler needs: {", ".join(missing)}. Install sam3 {TESTED_COMMIT} in the SAM 3.1 environment.')
    if os.getenv('SAM3_ALLOW_UNTESTED', '').lower() not in {'1', 'true', 'yes'}:
        raise Sam3VersionError(f'{problem} Masks could be wrong without any error. Install sam3 {TESTED_COMMIT}, or set '
                               'SAM3_ALLOW_UNTESTED=1 to use this one anyway, and run scripts/gpu_test.sh before labeling with it.')
    return f'WARNING: {problem} Used anyway because of SAM3_ALLOW_UNTESTED.'


if __name__ == '__main__':
    location = find_sam3(Path(os.environ['SAM_REPO_PATH']) if os.getenv('SAM_REPO_PATH') else None)
    print(location)
    for file, value in fingerprints(location).items():
        print(f"    '{file}': '{value}',{'' if value == TESTED_FILES[file] else '  # differs'}")
    print('missing:', ', '.join(missing_names(location)) or 'nothing')
