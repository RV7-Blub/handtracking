# Handtracking

Aplikasi Python yang melacak wajah dan tangan lewat webcam. Cubit lalu buka jari, dan muncul garis (jempol + telunjuk) atau objek 2D yang sudutnya menempel di ujung jari yang tadi bertemu. Tempelkan 10 ujung jari lalu buka tangan untuk memanggil globe neuron, 8 ujung jari untuk tesseract, atau 6 ujung jari untuk hologram tabung. Kuncupkan 5 jari satu tangan lalu buka untuk lingkaran mantra, jempol dan kelingking untuk sihir lite, atau jempol, jari tengah, dan jari manis untuk mini tesseract biru.

## Menjalankan
Klik dua kali `jalankan.bat` (butuh Python 3.11). Pertama kali di laptop baru, library dipasang dulu dan butuh internet.

Pilihan: `jalankan.bat --kamera 1` atau `jalankan.bat --video rekaman.mp4`

## Gerakan
| Gerakan | Hasil |
|---|---|
| Jempol + telunjuk satu tangan bertemu, lalu buka | Garis di antara kedua ujung jari |
| Jempol + telunjuk di **kedua tangan** bertemu, lalu buka (boleh bergantian, boleh berjauhan) | Segi empat, sudutnya di keempat ujung jari |
| Jempol + jari tengah atau manis bertemu, lalu buka | Persegi / segitiga / segi enam |
| Jempol + 2 atau 3 jari lain bertemu (misalnya telunjuk + tengah), lalu buka | Segi 3 atau 4 bebas |
| 5 jari satu tangan menguncup, lalu buka | Lingkaran mantra oranye berputar, makin dibuka makin besar. Bisa dua sekaligus, satu per tangan |
| Jempol + jari tengah + jari manis satu tangan bertemu, lalu buka | Mini tesseract biru berputar, makin dibuka makin besar. Bisa satu per tangan |
| Jempol + kelingking satu tangan bertemu, lalu buka | Sihir lite hijau dengan mata di tengah, cincinnya menempel di kedua ujung jari. Jari manis boleh ikut menempel |
| Cubitan dua tangan bertemu, lalu dibuka dan dijauhkan | Satu objek dengan sudut dari kedua tangan |
| Cubit lagi | Objek menutup, bukaan berikutnya membuat objek baru |
| 10 ujung jari bertemu (jempol-jempol, telunjuk-telunjuk, dst), lalu buka tangan | Globe neuron berputar di antara kedua tangan, makin dibuka makin besar |
| 6 ujung jari bertemu (jempol, telunjuk, dan jari tengah dengan pasangannya; manis dan kelingking dilipat), lalu buka tangan | Hologram tabung berputar di antara kedua tangan. Panjang dan miringnya mengikuti tangan, renggangkan jari supaya makin gemuk |
| 8 ujung jari bertemu (4 pasang; jempol **atau** kelingking dijauhkan), lalu buka tangan | Tesseract (kubus 4D) berputar di antara kedua tangan, ukuran dan miringnya mengikuti tangan |
| Ujung jari yang sama bertemu lagi, atau turunkan tangan | Globe / tesseract / tabung menutup |

## Tombol
`B` ganti bentuk (untuk cubitan jempol + tengah atau manis), `W` scan wajah, `T` garis tangan, `C` hapus semua objek, `Q` / `Esc` keluar.

## File
- `main.py`: kamera, deteksi MediaPipe, dan gambar
- `globe.py`: gambar globe neuron. Kecepatan putar: `PUTARAN`
- `tabung.py`: gambar hologram tabung. Kecepatan putar: `PUTARAN`
- `tesseract.py`: gambar tesseract dan mini tesseract biru. Kecepatan putar: `PUTARAN`
- `mantra.py`: gambar lingkaran mantra dan sihir lite. Kecepatan putar: `PUTARAN`
- `gestur.py`: logika cubit-buka, 5 jari, 6 jari, 8 jari, dan 10 jari. Kalau 5 jari susah terdeteksi, perbesar `JARAK_LIMA` dan `JARAK_LIMA_MAKS`; ukuran lingkarannya `BESAR_MANTRA`, untuk sihir lite `BESAR_LITE`, untuk mini tesseract `BESAR_MINI`. Kalau 8 jari susah terdeteksi, perbesar `JARAK_DELAPAN` atau perkecil `BEDA_SATU_JARI`. Kalau 6 jari susah terdeteksi, perbesar `JARAK_ENAM`; kalau malah terbaca 10 jari, perkecil `BEDA_JARI_LAIN`. Kalau 10 jari susah terdeteksi, perbesar `JARAK_SEPULUH`. Kalau cubitan terlalu sensitif atau susah terdeteksi, ubah `JARAK_CUBIT` di bagian atas
- `tes_gestur.py`: uji logika, jalankan dengan `python -m unittest tes_gestur`

Gambar kamera diproses di laptop dan tidak disimpan.
