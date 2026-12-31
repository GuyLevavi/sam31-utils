# Is training fast? What to watch and what to change

Nothing here was measured on a pod. The percentages are rules of thumb, and the memory figures were worked out on a CPU.

## The two-minute check

1. Start a run and wait for the line that starts with `{'speed/images_per_s'`. It comes after every epoch, also in `console.log`.
   Ignore epoch 1: files are not in memory yet and the GPU is warming up.
2. Read `speed/data_wait_pct`, the share of time the GPU waited for images:

| Waiting | What limits you | Go to |
|---|---|---|
| over 20% | loading images | **Loading is slow** |
| 5 to 20% | a bit of both | try more workers first |
| under 5% | the GPU | **The GPU is the limit** |

In MLflow, the **Speed** link at the top of the experiment shows the same numbers for all runs side by side.

## What the readings mean

| Reading | Good | Meaning |
|---|---|---|
| `speed/images_per_s` | higher | The number to compare. it/s x batch gives the same; it/s alone misleads when the batch differs |
| `speed/data_wait_pct` | under 5 | GPU waiting for images |
| `speed/val_pct` | under 20 | Share of an epoch spent on validation and saving, not on learning |
| `speed/peak_vram_reserved_GiB` | below your GPU share | Memory PyTorch held. `nvidia-smi` shows a little more |
| tag `batch_used` | same as `batch` | Lower means the GPU ran out of memory and Ultralytics halved the batch |

## Watch the hardware live

```bash
nvidia-smi dmon -s pum -d 1     # power, use, memory, every second
top                             # are the workers near 100%?
df -h /dev/shm                  # shared memory; full gives "Bus error"
cat /sys/fs/cgroup/cpu.max      # "800000 100000" = 8 cores, "max" = no limit
grep nr_throttled /sys/fs/cgroup/cpu.stat   # rising = you hit your CPU limit
```

- **Steady is healthy.** `sm` swinging between high and 0 every few batches means the GPU is starved. One dip per epoch is validation.
- **Trust power (`pwr`) more than use (`sm`).** `sm` can show 100% while the GPU does little. Power near the card's limit is real work.
- On a shared GPU, use and power can include other people's work, so speed can change during the day.

To keep these charts in MLflow, set this before training (fish: `set -x NAME value`):

```bash
export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true
export MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL=2
```

They appear as `system/...` in each run. Its CPU and RAM charts show the whole machine, not your pod, so use the commands above for those.

## What to change

Change one thing, compare `speed/images_per_s`, and stop when a change gains less than 10%.

**Loading is slow**
1. `+train.workers=16`, up to the cores your pod really has. It uses more `/dev/shm` and RAM.
2. If workers are mostly idle, storage is slow: copy the dataset to the pod's own disk.
3. If workers are at 100%, decode the images once: `python cache_npy.py <dataset>/images`. It takes about 12 times the disk space
   and can be slower on network storage. Finished runs stay finished.
4. Be careful with `+train.cache=ram`. Its safety check sees the whole machine's memory, so the pod can be killed.

**The GPU is the limit**
1. `python finetune.py dataset=<export> +study=speed` compares batch 16 and 32, `deterministic` on and off, and two kinds of half
   precision. Run it with nothing else on the GPU, then open the `speed` experiment.
2. `+train.compile=true` can help long runs. The first minutes are slow, and it is untested here.

**Validation takes long**: use fewer val frames, or accept it. It also picks the best epoch.

**Out of memory**: lower `train.batch` first. A smaller `train.imgsz` saves more but shrinks small targets.
At 1280 and batch 16, expect about 20 GB for YOLO26s, and about 1.7 times that for the P2 models (VisDrone and thermal).

## Two runs at once

Only worth it if one run leaves the GPU partly idle and both fit in memory. On a 40 GB share, two runs of 20 GB do not fit.
Add up images/s of both runs: if the total rises less than 20%, run them one after the other. Split the CPU cores between them.
The README says how to start a study this way.

## Before a study

Settle the speed settings first. A finished run is only skipped if every `train` setting is the same, so a later change trains everything again.
