#!/usr/bin/env python3

import argparse, json, os, queue, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
import torch.multiprocessing as mp

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- util
def list_images(src):
    p = Path(src)
    if p.is_file():
        return [str(p)]
    return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)


def pick_device(dev):
    if dev not in (None, "", "auto"):
        return dev
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(weights, engine, device, imgsz, half, batch):
    from ultralytics import YOLO
    model = YOLO(weights)
    if engine == "torch":
        return model
    # Ekspor sekali, lalu pakai file hasil ekspor (di-cache di samping weights).
    fmt = {"onnx": "onnx", "tensorrt": "engine", "openvino": "openvino", "coreml": "coreml"}[engine]
    kw = dict(format=fmt, imgsz=imgsz, half=half, batch=batch, verbose=False)
    if engine == "tensorrt":
        kw["device"] = device
    if engine == "coreml":
        kw["nms"] = False
    if engine in ("onnx", "tensorrt"):
        kw["dynamic"] = engine == "onnx"
    suffix = {"onnx": ".onnx", "tensorrt": ".engine",
              "openvino": "_openvino_model", "coreml": ".mlpackage"}[engine]
    cached = Path(weights).with_suffix("").as_posix() + suffix
    out = cached if Path(cached).exists() else model.export(**kw)  # ekspor sekali saja
    return YOLO(out, task="detect")


def to_records(paths, results):
    recs = []
    for p, r in zip(paths, results):
        b = r.boxes
        recs.append({
            "image": p,
            "detections": [
                {"cls": r.names[int(c)], "conf": round(float(s), 4),
                 "xyxy": [round(float(v), 1) for v in xy]}
                for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())
            ],
        })
    return recs


# ---------------------------------------------------------------- baseline
def run_baseline(paths, args):
    device = pick_device(args.device)
    model = load_model(args.weights, "torch", device, args.imgsz, False, 1)
    recs = []
    t0 = time.perf_counter()
    for p in paths:
        img = cv2.imread(p)
        r = model.predict(img, imgsz=args.imgsz, device=device, conf=args.conf,
                          half=False, verbose=False)
        recs += to_records([p], r)
    return recs, time.perf_counter() - t0


# ---------------------------------------------------------------- optimized
def prefetch_batches(paths, batch, n_threads, depth=4):
    """Baca & decode gambar paralel di thread pool; hasil batch dimasukkan
    ke antrean supaya GPU tidak pernah menunggu disk/JPEG decode."""
    q = queue.Queue(maxsize=depth)

    def producer():
        with ThreadPoolExecutor(n_threads) as ex:
            for i in range(0, len(paths), batch):
                chunk = paths[i:i + batch]
                q.put((chunk, list(ex.map(cv2.imread, chunk))))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


def worker(rank, shards, args, device, out_q):
    if device == "cpu":
        # Bagi core CPU rata antar proses supaya tidak saling rebutan.
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // len(shards)))
    else:
        torch.backends.cudnn.benchmark = True
    use_half = args.half and device != "cpu"
    if args.engine == "coreml":
        args.batch = 1  # model CoreML diekspor dengan batch tetap = 1
    model = load_model(args.weights, args.engine, device, args.imgsz, use_half, args.batch)

    paths = shards[rank]
    # Warm-up: kernel CUDA / cudnn autotune dikerjakan sebelum timer dihitung.
    if paths:
        warm = [cv2.imread(paths[0])] * min(args.batch, len(paths))
        model.predict(warm, imgsz=args.imgsz, device=device, half=use_half, verbose=False)

    recs, n_threads = [], args.io_threads
    t0 = time.perf_counter()
    for chunk, imgs in prefetch_batches(paths, args.batch, n_threads):
        res = model.predict(imgs, imgsz=args.imgsz, device=device, conf=args.conf,
                            half=use_half, batch=args.batch, verbose=False)
        recs += to_records(chunk, res)
    out_q.put((rank, recs, time.perf_counter() - t0))


def run_optimized(paths, args):
    if args.devices:
        devs = [d.strip() for d in args.devices.split(",")]
    else:
        devs = [pick_device(args.device)]
    if devs == ["cpu"] and args.procs > 1:
        devs = ["cpu"] * args.procs

    shards = [paths[i::len(devs)] for i in range(len(devs))]
    if len(devs) == 1:                       # tanpa overhead multiprocess
        q = queue.Queue()
        worker(0, shards, args, devs[0], q)
        _, recs, t = q.get()
        return recs, t

    ctx = mp.get_context("spawn")            # wajib "spawn" untuk CUDA
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i, shards, args, d, q))
             for i, d in enumerate(devs)]
    for p in procs: p.start()
    outs = [q.get() for _ in procs]
    for p in procs: p.join()
    recs = [r for _, rs, _ in sorted(outs) for r in rs]
    t = max(t for _, _, t in outs)  # selesai saat proses terlambat selesai
    return sorted(recs, key=lambda r: r["image"]), t


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder gambar atau satu file")
    ap.add_argument("--weights", default="yolo11n.pt", help="yolo11n/s/m/l/x.pt atau model sendiri")
    ap.add_argument("--mode", choices=["baseline", "optimized"], default="optimized")
    ap.add_argument("--device", default="auto", help="auto | cpu | 0 | mps")
    ap.add_argument("--devices", default="", help="multi-GPU, mis. 0,1,2,3  (atau 'cpu' + --procs)")
    ap.add_argument("--procs", type=int, default=1, help="jumlah proses paralel kalau CPU")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-half", dest="half", action="store_false", help="matikan FP16 di GPU")
    ap.add_argument("--io-threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--engine", choices=["torch", "onnx", "tensorrt", "openvino", "coreml"], default="torch")
    ap.add_argument("--out", default="detections.json")
    args = ap.parse_args()

    paths = list_images(args.source)
    if not paths:
        raise SystemExit(f"Tidak ada gambar di {args.source}")

    t0 = time.perf_counter()
    run = run_baseline if args.mode == "baseline" else run_optimized
    recs, t_inf = run(paths, args)
    dt = time.perf_counter() - t0

    Path(args.out).write_text(json.dumps(recs, indent=1))
    n_det = sum(len(r["detections"]) for r in recs)
    print(f"[{args.mode}] {len(paths)} gambar, {n_det} objek | "
          f"inferensi {t_inf:.2f} s = {len(paths)/t_inf:.1f} gambar/detik | "
          f"total {dt:.2f} s (termasuk muat model) | hasil -> {args.out}")


if __name__ == "__main__":
    main()