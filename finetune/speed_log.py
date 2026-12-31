"""Log training speed, data waiting time and peak VRAM to MLflow, once per epoch."""
import time
import mlflow
import torch

def add_speed_log(yolo):
    s = {}

    def epoch_start(t):
        s.update(t0=time.perf_counter(), mark=time.perf_counter(), wait=0.0, images=0)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def batch_start(t):                      # a batch just arrived: how long did we wait for it?
        s["wait"] += time.perf_counter() - s["mark"]

    def batch_end(t):
        s["images"] += t.batch_size
        s["mark"] = time.perf_counter()

    def epoch_end(t):
        took = time.perf_counter() - s["t0"]
        row = {"speed/images_per_s": s["images"] / took, "speed/data_wait_pct": 100 * s["wait"] / took}
        if torch.cuda.is_available():
            row["speed/peak_vram_used_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            row["speed/peak_vram_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
        s["val"] = time.perf_counter()
        print({k: round(v, 1) for k, v in row.items()})
        if mlflow.active_run():
            mlflow.log_metrics(row, step=t.epoch)

    def fit_epoch_end(t):                    # validation and saving are over; the final test of best.pt has no "val" mark
        if "val" in s:
            val = time.perf_counter() - s.pop("val")
            if mlflow.active_run():
                mlflow.log_metrics({"speed/val_pct": 100 * val / (time.perf_counter() - s["t0"])}, step=t.epoch)

    for event, function in {"on_train_epoch_start": epoch_start, "on_train_batch_start": batch_start,
                            "on_train_batch_end": batch_end, "on_train_epoch_end": epoch_end,
                            "on_fit_epoch_end": fit_epoch_end}.items():
        yolo.add_callback(event, function)
