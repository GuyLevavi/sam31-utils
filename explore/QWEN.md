# Qwen on the clips

`qwen.py` cuts every clip into segments of about 15 seconds. A Qwen vision model writes a caption and fills in fixed tags for each;
Qwen3-VL-Embedding turns the segment into a vector, so that you can search with a sentence. Nothing runs on your own GPU.

## Use

1. In `conf/qwen.yaml`, fill in `url` and `model` for `vlm` and `embedder`. `curl http://SERVER/v1/models` prints the model name.
   If the servers need a key: `export QWEN_API_KEY=...` (fish: `set -gx QWEN_API_KEY ...`).
2. Try it on one clip, and read the captions before you do them all:

```bash
python qwen.py videos=/data/clips/flight3.mp4
python qwen.py ask "Which way do the cars drive?" frame1.jpg frame2.jpg
python qwen.py videos=/data/clips                   # everything; clips that are done are kept
```

Any setting can be given on the command line, such as `seconds=30` or `vlm.model=other`. The clips are those of `prepare.py`; it needs
only `opencv`, `numpy`, `requests`, `pydantic` and `omegaconf`, which are all in `requirements.txt`.

**Tags** are the lists in `conf/qwen.yaml`. Change them freely: Qwen can only answer with a value from the list, and the clips are
done again on the next run, because their settings changed.

## Files

Next to `flight3.mp4`:

- `flight3.qwen.json`: `version`, `segments` (each with `start` and `end` in seconds, `caption`, and `tags`), `summary` of the whole clip,
  `embedding_model`, `settings`. Every tag is one value, except `activity`, which is a list. `modality` (`rgb`, `ir`, `mixed`, `unsure`)
  comes from `prepare.py`, not from Qwen.
- `flight3.qwen.npy`: one row per segment, length 1. `rows @ qwen.embed_text("trucks at night")` gives the similarities.

## Know before you trust it

- **Small objects**: Qwen can miss or miscount what is a few pixels large. Use it for the scene and what happens, YOLO for counting.
- **Infrared**: `about` says black-hot. If warm things are light in your footage, change it, or Qwen gets it backwards.
- **Search ranks, it does not decide**: the best match for "a boat" in clips without boats is still a match. Compare scores with
  those of a query that you know is there.

## If something fails

| message | cause |
|---|---|
| `cannot be reached` | address, or a proxy: add the server to `NO_PROXY` |
| certificate error (`SSLError`) | `export REQUESTS_CA_BUNDLE=/path/to/company-ca.pem` |
| `said 400` with `image` and `limit` | the server allows fewer images: lower `fps`, or ask for a higher `--limit-mm-per-prompt` |
| `said 400` with `context length` or `max_model_len` | too much input: lower `fps` (vlm) or `embed_frames` (embedder) |
| `did not keep to the format` | the server ignores `response_format: json_schema`; vLLM supports it |
| `said 400` about `chat_template_kwargs` or `add_special_tokens` | not vLLM: remove that line under `extra` |
