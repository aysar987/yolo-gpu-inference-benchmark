#!/usr/bin/env python3
"""
compare.py - Jalankan yolo_fast.py dengan beberapa konfigurasi lalu bandingkan kecepatannya.

  python compare.py --source image/              # otomatis pilih tes sesuai hardware
  python compare.py --source image/ --min-images 200

Gambar diperbanyak (disalin) sampai --min-images supaya selisih kecepatan terlihat.
Hasil: tabel di Terminal + perbandingan.csv
"""
import argparse, csv, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LINE = re.compile(r"inferensi ([\d.]+) s = ([\d.]+) gambar/detik \| total ([\d.]+) s")


def configs():
    cpus = os.cpu_count() or 2
    tests = [
        ("1. Baseline CPU (1 per 1, FP32)", ["--mode", "baseline", "--device", "cpu"]),
        (f"2. CPU {min(4, cpus)} proses paralel", ["--devices", "cpu", "--procs", str(min(4, cpus)), "--batch", "8"]),
    ]
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        tests += [
            ("3. Baseline GPU (1 per 1, FP32)", ["--mode", "baseline", "--device", "0"]),
            ("4. GPU batch 32, FP32", ["--device", "0", "--batch", "32", "--no-half"]),
            ("5. GPU batch 32 + FP16 + prefetch", ["--device", "0", "--batch", "32"]),
        ]
        if n > 1:
            tests.append((f"6. {n} GPU paralel", ["--devices", ",".join(map(str, range(n))), "--batch", "32"]))
        tests.append(("7. TensorRT FP16", ["--device", "0", "--engine", "tensorrt", "--batch", "16"]))
    elif torch.backends.mps.is_available():
        tests += [
            ("3. Baseline GPU Apple (1 per 1, FP32)", ["--mode", "baseline", "--device", "mps"]),
            ("4. MPS batch 16, FP32", ["--device", "mps", "--batch", "16", "--no-half"]),
            ("5. MPS batch 16 + FP16 + prefetch", ["--device", "mps", "--batch", "16"]),
            ("6. CoreML (GPU + Neural Engine)", ["--engine", "coreml"]),
        ]
    return tests


def prepare(src, n_min):
    imgs = [p for p in Path(src).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    if not imgs:
        sys.exit(f"Tidak ada gambar di {src}")
    if len(imgs) >= n_min:
        return str(src), None
    tmp = tempfile.mkdtemp(prefix="yolo_bench_")
    for i in range(n_min):
        p = imgs[i % len(imgs)]
        shutil.copy(p, Path(tmp) / f"{i:05d}{p.suffix}")
    print(f"Folder hanya berisi {len(imgs)} gambar, diperbanyak jadi {n_min} untuk pengujian.\n")
    return tmp, tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--min-images", type=int, default=200)
    ap.add_argument("--weights", default="yolo11n.pt")
    args = ap.parse_args()

    src, tmp = prepare(args.source, args.min_images)
    rows = []
    try:
        for name, extra in configs():
            print(f"> {name} ...", flush=True)
            cmd = [sys.executable, str(HERE / "yolo_fast.py"), "--source", src,
                   "--weights", args.weights, "--out", os.devnull, *extra]
            out = subprocess.run(cmd, capture_output=True, text=True)
            m = LINE.search(out.stdout)
            if not m:
                err = (out.stderr.strip().splitlines() or ["?"])[-1]
                print(f"  gagal: {err}")
                continue
            t_inf, fps, total = map(float, m.groups())
            rows.append((name, fps, t_inf, total))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    if not rows:
        sys.exit("Tidak ada tes yang berhasil.")
    base = rows[0][1]
    print(f"\n{'Konfigurasi':42} {'gambar/detik':>12} {'inferensi':>10} {'total':>8} {'speedup':>8}")
    print("-" * 84)
    for name, fps, t, total in rows:
        print(f"{name:42} {fps:12.1f} {t:9.2f}s {total:7.2f}s {fps / base:7.1f}x")
    with open("perbandingan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["konfigurasi", "gambar_per_detik", "inferensi_s", "total_s", "speedup_vs_baseline"])
        for name, fps, t, total in rows:
            w.writerow([name, round(fps, 2), round(t, 2), round(total, 2), round(fps / base, 2)])
    print("\nSpeedup dihitung terhadap baris pertama. Tabel disimpan ke perbandingan.csv")


if __name__ == "__main__":
    main()
