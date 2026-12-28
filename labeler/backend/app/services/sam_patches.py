"""Everything the labeler changes in the installed sam3 package, all at run time: its files are never touched.

These functions, and the calls into SAM's private methods in sam_tracker.py, rely on how one sam3 commit works inside.
sam_check.py refuses to start with another one; update TESTED_FILES there whenever something here follows a new sam3.
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
import inspect
import sys
from typing import Any


def preserve_prompt_cache(tracker: Any) -> bool:
    """Keep consolidated corrections when clearing nearby propagated memory.

    The local tracker's cleaner removes both kinds of non-conditioning outputs,
    but propagation assumes every consolidated-frame marker still has an output.
    Retain only these explicit corrections; ordinary propagated memory is cleared
    by the original implementation as before. Values are referenced, not copied.
    """
    original = getattr(tracker, '_clear_non_cond_mem_around_input', None)
    if not callable(original):
        return False
    if getattr(original, '_vsl_prompt_cache_guard', False):
        return True

    @wraps(original)
    def clear(inference_state: dict, frame_idx: int):
        key = 'non_cond_frame_outputs'
        protected = inference_state.get('consolidated_frame_inds', {}).get(key, set())
        mappings = [inference_state.get('output_dict', {}).get(key, {})]
        mappings.extend(output.get(key, {}) for output in inference_state.get('output_dict_per_obj', {}).values())
        saved = [(mapping, {frame: mapping[frame] for frame in protected if frame in mapping}) for mapping in mappings]
        try:
            return original(inference_state, frame_idx)
        finally:
            for mapping, outputs in saved:
                mapping.update(outputs)

    clear._vsl_prompt_cache_guard = True
    tracker._clear_non_cond_mem_around_input = clear
    return True


def align_multiplex_state_devices(state: Any) -> None:
    """Run mux/demux on the input device without moving offloaded cache tensors.

    SAM's transition matrices live on the tracker device, whereas cached pointers
    and memories may live on CPU. Borrow a small aligned matrix for each operation,
    restoring the state's original matrix even if the operation fails.
    """
    for name, matrix_name in (('mux', 'mux_matrix'), ('demux', 'demux_matrix')):
        original = getattr(state, name, None)
        if not callable(original) or getattr(original, '_vsl_mux_device_guard', False):
            continue

        def wrap(operation, attribute):
            @wraps(operation)
            def apply(x):
                matrix = getattr(state, attribute)
                if matrix.device == x.device and matrix.dtype == x.dtype:
                    return operation(x)
                aligned = matrix.to(device=x.device, dtype=x.dtype)
                setattr(state, attribute, aligned)
                try:
                    return operation(x)
                finally:
                    setattr(state, attribute, matrix)
            apply._vsl_mux_device_guard = True
            return apply

        setattr(state, name, wrap(original, matrix_name))


def align_multiplex_devices(tracker: Any) -> bool:
    controller = getattr(tracker, 'multiplex_controller', None)
    original = getattr(controller, 'get_state', None)
    if not callable(original):
        return False
    if getattr(original, '_vsl_mux_device_guard', False):
        return True

    @wraps(original)
    def get_state(*args, **kwargs):
        state = original(*args, **kwargs)
        align_multiplex_state_devices(state)
        return state

    get_state._vsl_mux_device_guard = True
    controller.get_state = get_state
    return True


def tolerate_uncached_frames(model: Any) -> bool:
    """SAM3.1 multiplex drops freshly tracked masks on frames it has not cached yet.

    In a partial propagation (and when a point prompt lands on a frame never visited),
    `_build_sam2_output` returns {} if `frame_idx` is missing from `cached_frame_outputs`,
    discarding the refined masks it was given; the empty result is then cached, which is
    why a *second* Propagate used to work. Treat an uncached frame as "no masks yet" so the
    new masks are returned (and cached) on the first run. `fetch_and_process_single_frame_results`
    gets the same guard instead of raising KeyError.
    """
    done = False
    for name in ('_build_sam2_output', 'fetch_and_process_single_frame_results'):
        original = getattr(model, name, None)
        if not callable(original):
            continue
        if getattr(original, '_vsl_uncached_guard', False):
            done = True
            continue

        def wrap(operation):
            @wraps(operation)
            def guarded(inference_state, frame_idx, *args, **kwargs):
                if isinstance(inference_state, dict) and frame_idx is not None:
                    inference_state.setdefault('cached_frame_outputs', {}).setdefault(frame_idx, {})
                return operation(inference_state, frame_idx, *args, **kwargs)
            guarded._vsl_uncached_guard = True
            return guarded

        setattr(model, name, wrap(original))
        done = True
    return done


def default_state_offload(tracker: Any, offload: bool) -> None:
    """The tracker's own init_state calls do not say where to keep its state; SAM_OFFLOAD_STATE_TO_CPU decides."""
    original = getattr(tracker, 'init_state', None)
    if original is None or 'offload_state_to_cpu' not in inspect.signature(original).parameters:
        return

    @wraps(original)
    def init_state(*args, **kwargs):
        kwargs.setdefault('offload_state_to_cpu', offload)
        return original(*args, **kwargs)
    tracker.init_state = init_state


def patch_multiplex_model(model: Any, track_from_masks: bool) -> None:
    """All fixes and settings of the SAM 3.1 multiplex model."""
    tracker = getattr(model, 'tracker', None)
    if tracker is not None:
        preserve_prompt_cache(tracker)
        align_multiplex_devices(tracker)
    guarded = tolerate_uncached_frames(model)
    for name, value in {
        "hotstart_delay": 0,
        "masklet_confirmation_enable": False,
        "postprocess_batch_size": 1,
    }.items():
        if hasattr(model, name):
            setattr(model, name, value)
    if track_from_masks:
        model.max_num_objects = 128  # the model's own default; the predictor's 16 also cuts what a text prompt finds
    print(
        "SAM3.1 multiplex interactive tracking config: "
        f"uncached_frame_guard={guarded}, "
        f"hotstart_delay={getattr(model, 'hotstart_delay', None)}, "
        f"masklet_confirmation_enable={getattr(model, 'masklet_confirmation_enable', None)}, "
        f"postprocess_batch_size={getattr(model, 'postprocess_batch_size', None)}",
        flush=True,
    )


@contextmanager
def lazy_frame_source(model, loader: Any):  # a LazyFrameLoader
    """Adapt the checked-in SAM loaders without replacing official init_state.

    The caller must serialize model operations while module loader references
    are temporarily installed. No background loader is started.
    """
    modules = {sys.modules.get(cls.__module__) for cls in type(model).__mro__}
    modules = {module for module in modules if module and hasattr(module, 'load_resource_as_video_frames')}
    if not modules:
        raise RuntimeError('Unsupported SAM init_state frame loader; refusing eager video loading')
    def load_frames(*args, **kwargs):
        return loader, loader.video_height, loader.video_width
    with ExitStack() as stack:
        for module in modules:
            original = module.load_resource_as_video_frames
            stack.callback(setattr, module, 'load_resource_as_video_frames', original)
            module.load_resource_as_video_frames = load_frames
        yield
