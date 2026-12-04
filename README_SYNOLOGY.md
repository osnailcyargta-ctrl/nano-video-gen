# Nano Video Gen - Synology NAS package (port 1134)

Generator video AI (PyTorch transformer, dilatih from scratch) yang jalan di NAS.
Web UI-nya mobile-friendly: prompt bar, effort selector (Fast/Normal/Max), durasi
4-10 detik, upload 1-2 gambar (frame awal/akhir), riwayat sesi, download MP4.

Dua cara install. Pilih salah satu.

## Cara A - Container Manager (paling gampang, DSM 7.2+)

1. Copy folder ini (misalnya) ke `/volume1/docker/nano-video-gen/` via File Station / SMB.
2. Buka **Container Manager** -> **Project** -> **Create**.
3. Path: pilih folder di atas. Container Manager akan membaca `docker-compose.yml`.
4. Start. Web UI: `http://<IP-NAS>:1134`

Cek log di Container Manager bila gagal start. Model load ~10 detik
sebelum siap menerima request.

## Cara B - Manual via SSH (tanpa Docker)

```bash
ssh admin@<IP-NAS>
cd /volume1/apps/nano-video-gen
bash start.sh          # bikin venv, install deps, jalan di port 1134
```

Agar jalan terus: **Control Panel -> Task Scheduler -> Create -> Triggered Task**
- Event: Boot-up
- Command: `bash /volume1/apps/nano-video-gen/start.sh >> /volume1/apps/nano-video-gen/server.log 2>&1`

## Endpoint API

| Method | Path | Keterangan |
|---|---|---|
| GET | `/` | Web UI (prompt bar + effort + upload gambar + riwayat) |
| GET | `/health` | JSON status + daftar effort level |
| GET | `/api/stats` | JSON statistik model/ukuran |
| POST | `/api/generate` | JSON: `{prompt, seconds, effort, seed, img1, img2}` (gambar = dataURL base64) -> JSON metadata + id |
| GET | `/api/video/<id>.mp4` | File video hasil generate (mendukung Range) |
| POST | `/generate` | Legacy multipart, langsung balas MP4 |

Contoh:

```bash
# text-to-video, effort max
curl -X POST http://<IP-NAS>:1134/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"bola merah memantul cepat di siang hari","seconds":5,"effort":"max"}'

# interpolasi 2 gambar (frame pertama -> frame terakhir), lewat UI atau:
curl -X POST http://<IP-NAS>:1134/generate \
  -F "prompt=ball bouncing" -F "seconds=6" \
  -F "img1=@frame_awal.png" -F "img2=@frame_akhir.png" -o out.mp4
```

## Effort model

| Level | Pass denoising transformer | Keterangan |
|---|---|---|
| fast | 3 | tercepat, hasil paling dekat ke contoh training |
| normal | 4 | default, seimbang |
| max | 7 | paling halus, paling nurut prompt |

## Catatan performa

- CPU-only; di sandbox diseprom 0.9-1.2s CPU per detik video. Di CPU NAS tipikal
  5-30 detik per video tergantung chipset.
- Peak RAM proses terukur **402 MB** (budget 750 MB) - generate diserialisasi
  (satu request dalam satu waktu) supaya RAM aman.
- Model & kode sama persis dengan repo GitHub; package ini TIDAK dipush ke GitHub.
