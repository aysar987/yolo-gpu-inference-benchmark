# yolo-gpu-inference-benchmark

Deteksi objek dengan YOLO11 yang dioptimalkan untuk GPU dan pemrosesan paralel, plus alat untuk mengukur seberapa besar percepatannya dibanding cara biasa.

Berjalan di **Mac Apple Silicon** (MPS / CoreML), **GPU NVIDIA** (CUDA / TensorRT), maupun **CPU**.

## Fitur

- **Mode baseline**: memproses gambar satu per satu dengan FP32, sebagai pembanding.
- **Mode optimized**:
  - inferensi per batch
  - FP16 di GPU
  - membaca dan men-decode gambar secara paralel di latar belakang (prefetch), sehingga GPU tidak menunggu disk
  - warm-up sebelum waktu diukur
  - multi-GPU, atau beberapa proses paralel di CPU
- **Engine alternatif**: ekspor otomatis ke CoreML, TensorRT, ONNX, atau OpenVINO.
- **Benchmark otomatis**: `compare.py` menjalankan semua konfigurasi yang cocok dengan hardware Anda, lalu menampilkan tabel speedup.

## Instalasi

Butuh Python 3.10 atau lebih baru.

```bash
git clone https://github.com/<username>/yolo-gpu-inference-benchmark.git
cd yolo-gpu-inference-benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Bobot model `yolo11n.pt` akan diunduh otomatis saat pertama kali dijalankan.

## Cara pakai

Taruh gambar (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`) di folder `image/`, lalu:

```bash
# Baseline (tidak dioptimalkan)
python yolo_fast.py --source image/ --mode baseline --device cpu

# Optimized di GPU Apple
python yolo_fast.py --source image/ --device mps --batch 16

# Optimized dengan CoreML (GPU + Neural Engine)
python yolo_fast.py --source image/ --engine coreml

# GPU NVIDIA
python yolo_fast.py --source image/ --device 0 --batch 32
python yolo_fast.py --source image/ --devices 0,1          # 2 GPU paralel
python yolo_fast.py --source image/ --engine tensorrt
```

Tanpa `--mode`, program berjalan dalam mode optimized.

### Opsi penting

| Opsi | Default | Keterangan |
|---|---|---|
| `--source` | (wajib) | folder gambar atau satu file |
| `--mode` | `optimized` | `baseline` atau `optimized` |
| `--device` | `auto` | `auto`, `cpu`, `mps`, atau nomor GPU (`0`) |
| `--batch` | `16` | jumlah gambar per batch |
| `--engine` | `torch` | `torch`, `coreml`, `tensorrt`, `onnx`, `openvino` |
| `--weights` | `yolo11n.pt` | model YOLO lain (`yolo11s.pt`, dst.) atau model sendiri |
| `--no-half` | | matikan FP16 |
| `--out` | `detections.json` | file hasil |

## Output

Terminal menampilkan ringkasan seperti ini (angkanya hanya contoh):

```
[optimized] 200 gambar, 900 objek | inferensi 2.12 s = 94.6 gambar/detik | total 3.33 s (termasuk muat model) | hasil -> detections.json
```

File JSON berisi objek yang terdeteksi di setiap gambar:

```json
{
 "image": "image/bus.jpg",
 "detections": [
  {"cls": "bus", "conf": 0.9408, "xyxy": [22.9, 231.4, 805.3, 756.8]}
 ]
}
```

- `cls`: kelas objek
- `conf`: tingkat keyakinan (0–1)
- `xyxy`: kotak pembatas dalam piksel (kiri, atas, kanan, bawah)

## Benchmark

```bash
python compare.py --source image/
```

Kalau isi folder kurang dari 200 gambar (bisa diatur dengan `--min-images`), gambar akan disalin berulang ke folder sementara supaya selisih kecepatannya terlihat. Hasilnya ditampilkan sebagai tabel dan disimpan ke `perbandingan.csv`.

Contoh hasil di **Apple M2**, model `yolo11n.pt`:

| Konfigurasi | Gambar/detik | Speedup |
|---|---:|---:|
| Baseline CPU (1 per 1, FP32) | 28.8 | 1.00× |
| CPU 4 proses paralel | 18.8 | 0.65× |
| Baseline GPU Apple (1 per 1, FP32) | 37.7 | 1.31× |
| MPS batch 16, FP32 | 76.1 | 2.64× |
| **MPS batch 16 + FP16 + prefetch** | **94.6** | **3.28×** |
| CoreML (GPU + Neural Engine) | 82.5 | 2.86× |

Hasil akan berbeda di hardware lain. Pada M2, kombinasi batch, FP16, dan prefetch di MPS adalah yang tercepat. Memecah pekerjaan ke beberapa proses CPU justru lebih lambat, karena PyTorch sudah memakai semua core dalam satu proses.

## Catatan

- Mode optimized bisa menghasilkan confidence yang sedikit berbeda dari baseline. Penyebabnya adalah FP16 dan padding gambar ke ukuran persegi saat diproses per batch. Objek yang terdeteksi umumnya tetap sama.
- Model CoreML diekspor dengan ukuran batch tetap 1.

## Lisensi

Kode ini menggunakan [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), yang berlisensi AGPL-3.0.
