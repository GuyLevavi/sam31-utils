#!/usr/bin/env python3
"""linkemu.py - TCP proxy that emulates a slow tunnel and counts bytes per user action.

  python3 linkemu.py --listen 127.0.0.1:7000 --target 127.0.0.1:6080 --mbps 20 --rtt-ms 40 --log run.csv

- Bandwidth cap per direction (token bucket, --mbps; 0 = unlimited) and fixed added delay (--rtt-ms/2 each way).
- Prints a "burst" line whenever traffic stops for --gap-ms: bytes down/up and how long the burst took to
  arrive through the emulated link. One burst ~= one user action (frame step, click, pan stroke).
- --log writes one CSV row per burst. Stdlib only (runs on the pod's /usr/bin/python3 too).
Measurement aid only; not part of the running kit.
"""
import argparse, asyncio, csv, sys, time


class Meter:
    def __init__(self, gap, log):
        self.gap, self.log = gap, log
        self.down = self.up = 0
        self.t0 = self.t_last = None
        self.n = 0
        self.msgs = 0                      # websocket messages server->client in this burst (~screen updates)
        self.w = csv.writer(open(log, "w", newline="")) if log else None
        if self.w:
            self.w.writerow(["burst", "start_s", "dur_ms", "down_bytes", "up_bytes", "ws_msgs"])
        self.start = time.monotonic()

    def add(self, nbytes, down, t):
        if self.t0 is None:
            self.t0 = t
        if down:
            self.down += nbytes
        else:
            self.up += nbytes
        self.t_last = t

    async def watch(self):
        while True:
            await asyncio.sleep(self.gap / 4)
            if self.t0 is not None and time.monotonic() - self.t_last > self.gap:
                self.n += 1
                dur = (self.t_last - self.t0) * 1000
                rate = self.msgs / (dur / 1000) if dur > 50 else 0
                print(f"burst {self.n:4d} @{self.t0 - self.start:8.2f}s  {dur:8.0f} ms  "
                      f"down {self.down / 1e3:10.1f} kB  up {self.up / 1e3:8.1f} kB  "
                      f"ws_msgs {self.msgs:4d} ({rate:5.1f}/s)", flush=True)
                if self.w:
                    self.w.writerow([self.n, f"{self.t0 - self.start:.3f}", f"{dur:.0f}", self.down, self.up, self.msgs])
                    sys.stdout.flush()
                self.down = self.up = 0
                self.msgs = 0
                self.t0 = None


class WsCounter:
    """Counts websocket frames with FIN set in a server->client byte stream (after the 101 upgrade)."""
    def __init__(self):
        self.buf = b""
        self.upgraded = False
        self.need = 0                      # payload bytes still to skip

    def feed(self, data):
        n = 0
        if not self.upgraded:
            self.buf += data
            i = self.buf.find(b"\r\n\r\n")
            if i < 0:
                self.buf = self.buf[-65536:]
                return 0
            head, data = self.buf[:i], self.buf[i + 4:]
            self.buf = b""
            if not head.startswith(b"HTTP/1.1 101"):
                return 0                   # plain HTTP: next response starts after the body; ignore
            self.upgraded = True
        data = self.buf + data
        self.buf = b""
        pos = 0
        while True:
            if self.need:
                k = min(self.need, len(data) - pos)
                pos += k
                self.need -= k
                if self.need:
                    break
            if len(data) - pos < 2:
                break
            b0, b1 = data[pos], data[pos + 1]
            ln, hl = b1 & 0x7F, 2
            if ln == 126:
                if len(data) - pos < 4:
                    break
                ln, hl = int.from_bytes(data[pos + 2:pos + 4], "big"), 4
            elif ln == 127:
                if len(data) - pos < 10:
                    break
                ln, hl = int.from_bytes(data[pos + 2:pos + 10], "big"), 10
            if b1 & 0x80:
                hl += 4
            if len(data) - pos < hl:
                break
            if b0 & 0x80 and (b0 & 0x0F) in (0, 1, 2):
                n += 1
            pos += hl
            self.need = ln
        self.buf = data[pos:]
        return n


LINK_FREE_AT = {True: 0.0, False: 0.0}    # one shared link per direction, across all connections


async def pipe(reader, writer, bps, delay, meter, down):
    ws = WsCounter() if down else None
    q = asyncio.Queue()

    async def deliver():
        while True:
            at, data = await q.get()
            if data is None:
                break
            wait = at - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                writer.write(data)
                await writer.drain()
            except (ConnectionError, OSError):
                break
            meter.add(len(data), down, time.monotonic())
            if ws:
                meter.msgs += ws.feed(data)
        try:
            writer.close()
        except Exception:
            pass

    task = asyncio.create_task(deliver())
    try:
        while True:
            data = await reader.read(16384)
            if not data:
                break
            now = time.monotonic()
            tx = len(data) * 8 / bps if bps else 0.0
            free_at = LINK_FREE_AT[down] = max(now, LINK_FREE_AT[down]) + tx
            await q.put((free_at + delay, data))
            if bps and free_at - now > 0.25:          # backpressure: don't buffer seconds of data
                await asyncio.sleep(free_at - now - 0.25)
    except (ConnectionError, OSError):
        pass
    await q.put((0, None))
    await task


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:7000")
    ap.add_argument("--target", required=True)
    ap.add_argument("--mbps", type=float, default=0.0)
    ap.add_argument("--rtt-ms", type=float, default=0.0)
    ap.add_argument("--gap-ms", type=float, default=300.0)
    ap.add_argument("--log")
    a = ap.parse_args()
    lh, lp = a.listen.rsplit(":", 1)
    th, tp = a.target.rsplit(":", 1)
    bps = a.mbps * 1e6
    delay = a.rtt_ms / 2000
    meter = Meter(a.gap_ms / 1000, a.log)

    async def handle(cr, cw):
        try:
            sr, sw = await asyncio.open_connection(th, int(tp))
        except OSError as e:
            print("connect failed:", e, flush=True)
            cw.close()
            return
        await asyncio.gather(pipe(cr, sw, bps, delay, meter, False), pipe(sr, cw, bps, delay, meter, True))

    srv = await asyncio.start_server(handle, lh, int(lp))
    print(f"linkemu {a.listen} -> {a.target}  {a.mbps or 'unlimited'} Mbit/s  rtt +{a.rtt_ms} ms", flush=True)
    asyncio.create_task(meter.watch())
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
