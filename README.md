# AI Nutrition Track

Aplikasi pelacakan nutrisi makanan berbasis FastAPI, Ultralytics YOLO26, Gemini Vision (opsional), dan Supabase (opsional).

## Struktur Proyek

```text
.
|-- app/
|   |-- __init__.py
|   |-- config.py
|   |-- main.py
|   |-- models/
|   |   |-- __init__.py
|   |   `-- schemas.py
|   `-- services/
|       |-- __init__.py
|       |-- gemini_service.py
|       |-- supabase_service.py
|       `-- vision_service.py
|-- scripts/
|   `-- train_yolo26.py
|-- index.html
|-- main.py
|-- requirements.txt
|-- supabase_schema.sql
`-- .env.example
```

## Menjalankan Server

1. Aktifkan virtual environment dan pasang dependensi:
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env`, lalu isi variabel sesuai kebutuhan (`GEMINI_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `YOLO_MODEL_PATH`).
3. Jalankan server FastAPI:
   ```powershell
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   atau:
   ```powershell
   python main.py
   ```
4. Buka `http://localhost:8000` di browser.

## Setup Tabel Supabase

1. Buka **Supabase SQL Editor** pada proyek Anda.
2. Jalankan seluruh isi file `supabase_schema.sql` untuk membuat tabel `public.food_catalog` (beserta 13 data awal makanan Indonesia) dan `public.meal_logs`.
3. Isi `SUPABASE_URL` dan `SUPABASE_KEY` pada file `.env`. Jika belum diisi, aplikasi otomatis berjalan dengan katalog fallback lokal dan penyimpanan log di `localStorage` browser.

## Training & Export YOLO26

Gunakan `scripts/train_yolo26.py` untuk melatih bobot `yolo26s.pt` (atau varian YOLO26 lain) pada dataset format YOLO (`data.yaml`):

```powershell
python scripts/train_yolo26.py --model yolo26s.pt --data datasets/food-indo/data.yaml --epochs 50 --batch 8 --eval-test --export-format onnx --deploy
```

Opsi utama:
- `--model`: bobot dasar YOLO26 (`yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, atau checkpoint).
- `--eval-test`: evaluasi pada split `test` setelah training selesai.
- `--export-format`: ekspor model (`onnx`, `torchscript`, `openvino`, `engine`).
- `--deploy`: mencadangkan `best.pt` lama menjadi `best_backup.pt` dan menyalin hasil training terbaru ke `best.pt`.

## Daftar Endpoint API

- `GET /` : Antarmuka web Nutrition Track (`index.html`).
- `GET /api/health` : Status engine YOLO26, kelas aktif, status Gemini, dan koneksi Supabase.
- `GET /api/foods` : Katalog referensi gizi per 100g dan porsi default (`SUPABASE` atau `LOCAL_FALLBACK`).
- `GET /api/logs` : Daftar catatan makan dari Supabase.
- `POST /api/logs` : Simpan catatan makan baru ke `meal_logs`.
- `DELETE /api/logs/date/{log_date}` : Hapus seluruh log pada tanggal `YYYY-MM-DD`.
- `DELETE /api/logs/{log_id}` : Hapus satu log berdasarkan ID.
- `POST /predict` : Deteksi komponen makanan dari unggahan gambar (`JPG`/`PNG`/`WEBP`, maks. 10 MB) dengan hasil `box_2d`, `suggested_weight_g`, dan nilai gizi per 100g.
