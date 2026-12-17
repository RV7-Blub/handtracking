# Handtracking

Aplikasi Python yang melacak wajah dan tangan lewat webcam. Cubit lalu buka jari, dan muncul objek 2D yang sudutnya menempel di ujung jari yang tadi bertemu. Tempelkan 10 ujung jari lalu buka tangan untuk memanggil globe neuron.

## Menjalankan
Klik dua kali `jalankan.bat` (butuh Python 3.11). Pertama kali di laptop baru, library dipasang dulu dan butuh internet.

Pilihan: `jalankan.bat --kamera 1` atau `jalankan.bat --video rekaman.mp4`

## Gerakan
| Gerakan | Hasil |
|---|---|
| Jempol + 1 jari bertemu, lalu buka | Persegi / segitiga / segi enam |
| Jempol + 2, 3, atau 4 jari bertemu, lalu buka | Segi 3, 4, atau 5 bebas |
| Cubitan dua tangan bertemu, lalu dibuka dan dijauhkan | Satu objek dengan sudut dari kedua tangan |
| Cubit lagi | Objek menutup, bukaan berikutnya membuat objek baru |
| 10 ujung jari bertemu (jempol-jempol, telunjuk-telunjuk, dst), lalu buka tangan | Globe neuron berputar di antara kedua tangan, makin dibuka makin besar |
| 10 ujung jari bertemu lagi, atau turunkan tangan | Globe menutup |

## Tombol
`B` ganti bentuk (untuk cubitan dua jari), `W` scan wajah, `T` garis tangan, `C` hapus objek dan globe, `Q` / `Esc` keluar.

## File
- `main.py`: kamera, deteksi MediaPipe, dan gambar
- `globe.py`: gambar globe neuron. Kecepatan putar: `PUTARAN`
- `gestur.py`: logika cubit-buka dan 10 jari. Kalau 10 jari susah terdeteksi, perbesar `JARAK_SEPULUH`. Kalau cubitan terlalu sensitif atau susah terdeteksi, ubah `JARAK_CUBIT` di bagian atas
- `tes_gestur.py`: uji logika, jalankan dengan `python -m unittest tes_gestur`

Gambar kamera diproses di laptop dan tidak disimpan.
