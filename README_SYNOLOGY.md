# Nano Video Gen - Synology NAS package (port 1134)

Dua cara install. Pilih salah satu.

## Cara A - Container Manager (paling gampang, DSM 7.2+)

1. Copy folder ini (misalnya) ke `/volume1/docker/nano-video-gen/` via File Station / SMB.
2. Buka **Container Manager** -> **Project** -> **Create**.
3. Path: pilih folder di atas. Container Manager akan membaca `docker-compose.yml`.
4. Start. Web UI: `http://<IP-NAS>:1134`

Cek log di Container Manager bila gagal start. Model butuh ~30 detik load
pertama kali sebelum siap menerima request.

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
| GET | `/` | Web UI (form prompt + upload gambar) |
| GET | `/health` | JSON status |
| POST | `/generate` | multipart: `prompt`, `seconds` (4-10), `img1`, `img2` (opsional) |

Contoh:

```bash
curl -X POST http://<IP-NAS>:1134/generate \
  -F "prompt=bola merah memantul cepat di siang hari" \
  -F "seconds=5" -o out.mp4

# interpolasi 2 gambar (frame pertama -> frame terakhir)
curl -X POST http://<IP-NAS>:1134/generate \
  -F "prompt=ball bouncing" -F "seconds=6" \
  -F "img1=@frame_awal.png" -F "img2=@frame_akhir.png" -o out.mp4
```

## Catatan performa

- CPU-only, ~30-60 detik per video tergantung CPU NAS.
- Peak RAM proses terukur di bawah 750 MB (lihat README statistik).
- Model & kode sama persis dengan repo GitHub; package ini TIDAK dipush ke GitHub.
