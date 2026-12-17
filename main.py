"""Scan wajah dan tangan lewat webcam, lalu buat garis dan objek 2D dari cubit-buka,
globe neuron dari 10 ujung jari, tesseract dari 8, hologram tabung dari 6,
lingkaran mantra dari 5 jari satu tangan, sihir lite dari jempol + kelingking,
dan mini tesseract dari jempol + jari tengah + jari manis."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Harus sebelum import cv2: tanpa ini kamera MSMF bisa lama sekali terbuka.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import mediapipe as mp
import numpy as np

from gestur import BENTUK, PelacakGestur
from globe import GlobeNeuron
from mantra import LingkaranMantra, SihirLite
from tabung import HologramTabung
from tesseract import MiniTesseract, Tesseract

JENDELA = "Gestur 2D"
LEBAR_PROSES = 640  # deteksi memakai gambar kecil supaya lancar
WARNA = [(255, 190, 60), (110, 90, 255), (120, 220, 90), (60, 190, 255), (230, 110, 200)]
PUTIH = (255, 255, 255)

mp_wajah = mp.solutions.face_mesh
mp_tangan = mp.solutions.hands


def tanpa_dobel(hubungan):
    """Garis A-B dan B-A cukup digambar sekali."""
    return np.array(sorted({tuple(sorted(h)) for h in hubungan}))


JARING_WAJAH = tanpa_dobel(mp_wajah.FACEMESH_TESSELATION)
KONTUR_WAJAH = tanpa_dobel(mp_wajah.FACEMESH_CONTOURS)
TULANG_TANGAN = tanpa_dobel(mp_tangan.HAND_CONNECTIONS)


def ke_piksel(landmark, lebar, tinggi):
    return np.array([(p.x * lebar, p.y * tinggi) for p in landmark.landmark])


def gambar_garis(frame, titik, hubungan, warna):
    segmen = titik.round().astype(np.int32)[hubungan]
    cv2.polylines(frame, list(segmen), False, warna, 1, cv2.LINE_AA)


def gambar_wajah(frame, titik):
    gambar_garis(frame, titik, JARING_WAJAH, (120, 120, 120))
    gambar_garis(frame, titik, KONTUR_WAJAH, (230, 230, 200))
    x1, y1 = titik.min(axis=0).astype(int) - 12
    x2, y2 = titik.max(axis=0).astype(int) + 12
    cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 230, 200), 1, cv2.LINE_AA)
    tulis(frame, "WAJAH", (x1, y1 - 8))


def gambar_tangan(frame, titik):
    gambar_garis(frame, titik, TULANG_TANGAN, (200, 200, 200))
    for x, y in titik.round().astype(int):
        cv2.circle(frame, (int(x), int(y)), 3, PUTIH, -1, cv2.LINE_AA)


def gambar_objek(frame, poligon, ujung, nomor):
    warna = WARNA[nomor % len(WARNA)]
    titik = poligon.round().astype(np.int32)
    x, y, w, h = cv2.boundingRect(titik)
    x1, y1 = max(x, 0), max(y, 0)
    daerah = frame[y1 : max(y + h, 0), x1 : max(x + w, 0)]  # cukup olah sekitar objek
    if len(titik) > 2 and daerah.size:  # garis tidak punya isi
        lapisan = daerah.copy()
        cv2.fillPoly(lapisan, [titik - (x1, y1)], warna, cv2.LINE_AA)
        cv2.addWeighted(lapisan, 0.5, daerah, 0.5, 0, daerah)
    cv2.polylines(frame, [titik], True, warna, 3, cv2.LINE_AA)
    for x, y in ujung.round().astype(int):
        cv2.circle(frame, (int(x), int(y)), 9, warna, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), 9, PUTIH, 2, cv2.LINE_AA)


def gambar_jari_terhubung(frame, ujung):
    """Tanda bahwa jari sudah terbaca dan objeknya siap dibuka."""
    for x, y in ujung.round().astype(int).tolist():
        cv2.circle(frame, (x, y), 9, (255, 190, 70), 2, cv2.LINE_AA)
    x, y = ujung.mean(axis=0)
    tulis(frame, f"{len(ujung)} JARI TERHUBUNG - buka tangan", (x - 150, ujung[:, 1].min() - 24))


def tulis(frame, teks, posisi):
    posisi = (int(posisi[0]), int(posisi[1]))
    cv2.putText(frame, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, 0.55, PUTIH, 1, cv2.LINE_AA)


def peringatan_hitam(frame):
    """Kamera yang sedang dipakai program lain sering mengirim gambar hitam total."""
    if frame[::16, ::16].max() > 8:
        return
    y = frame.shape[0] // 2
    tulis(frame, "KAMERA MENGIRIM GAMBAR HITAM", (60, y - 30))
    tulis(frame, "1. Tutup jendela Gestur 2D lain dan aplikasi yang memakai kamera", (60, y))
    tulis(frame, "2. Cek penutup atau tombol privasi kamera di laptop", (60, y + 30))


class Aplikasi:
    def __init__(self):
        self.pelacak = PelacakGestur()
        self.globe = GlobeNeuron()
        self.tabung = HologramTabung()
        self.sihir = {"mantra": LingkaranMantra(), "lite": SihirLite(), "mini": MiniTesseract()}
        self.tesseract = Tesseract()
        self.tampil_wajah = True
        self.tampil_tangan = True
        # Satu pekerja per model: keduanya jalan bersamaan, urutan frame tetap terjaga.
        self.kerja_wajah = ThreadPoolExecutor(1)
        self.kerja_tangan = ThreadPoolExecutor(1)
        self.wajah = mp_wajah.FaceMesh(max_num_faces=2)
        self.tangan = mp_tangan.Hands(
            max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6
        )

    def mulai_deteksi(self, frame):
        """Deteksi wajah dan tangan bersamaan di latar, tanpa menunggu hasilnya."""
        tinggi, lebar = frame.shape[:2]
        kecil = cv2.resize(frame, (LEBAR_PROSES, round(tinggi * LEBAR_PROSES / lebar)))
        rgb = cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB)
        wajah = self.kerja_wajah.submit(self.wajah.process, rgb) if self.tampil_wajah else None
        return wajah, self.kerja_tangan.submit(self.tangan.process, rgb)

    def gambar(self, frame, deteksi, waktu):
        """Gambar hasil deteksi di frame-nya. Mengembalikan (jumlah wajah, tangan)."""
        tinggi, lebar = frame.shape[:2]
        wajah, tangan = deteksi
        hasil = (wajah.result().multi_face_landmarks or []) if wajah else []
        semua_wajah = [ke_piksel(w, lebar, tinggi) for w in hasil]
        hasil = tangan.result().multi_hand_landmarks or []
        semua_tangan = [ke_piksel(t, lebar, tinggi) for t in hasil]
        self.pelacak.perbarui(semua_tangan, waktu)

        for titik in semua_wajah:
            gambar_wajah(frame, titik)
        if self.tampil_tangan:
            for titik in semua_tangan:
                gambar_tangan(frame, titik)
        for objek in self.pelacak.objek():
            gambar_objek(frame, *objek)
        for jenis, sihir in self.sihir.items():
            for pusat, radius, ujung, menempel in self.pelacak.mantra(jenis):
                sihir.gambar(frame, pusat, radius, waktu)
                if menempel:
                    gambar_jari_terhubung(frame, ujung)
        globe = self.pelacak.globe
        if globe.jenis == "tabung":
            self.tabung.gambar(
                frame, globe.pusat, globe.sumbu, globe.radius, globe.radius * globe.gemuk, waktu
            )
        elif globe.jenis == "tesseract":
            self.tesseract.gambar(frame, globe.pusat, globe.sumbu, globe.radius, waktu)
        else:
            self.globe.gambar(frame, globe.pusat, globe.radius, waktu)
        if globe.status == "siap":
            gambar_jari_terhubung(frame, globe.ujung)
        return len(semua_wajah), len(semua_tangan)

    def tombol(self, kode):
        """Mengembalikan False kalau aplikasi harus ditutup."""
        if kode in (ord("q"), 27):
            return False
        if kode == ord("b"):
            self.pelacak.bentuk = (self.pelacak.bentuk + 1) % len(BENTUK)
        elif kode == ord("w"):
            self.tampil_wajah = not self.tampil_wajah
        elif kode == ord("t"):
            self.tampil_tangan = not self.tampil_tangan
        elif kode == ord("c"):
            self.pelacak.hapus_semua()
        return True

    def tutup(self):
        self.kerja_wajah.shutdown()
        self.kerja_tangan.shutdown()
        self.wajah.close()
        self.tangan.close()


def buka_sumber(args):
    if args.video:
        return cv2.VideoCapture(args.video)
    # MSMF dulu: di laptop ini 30 FPS, sedangkan DSHOW cuma sekitar 18 FPS.
    daftar_api = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    for api in daftar_api:
        kamera = cv2.VideoCapture(args.kamera, api)
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        kamera.set(cv2.CAP_PROP_FPS, 30)
        if kamera.read()[0]:
            break
        kamera.release()
    return kamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kamera", type=int, default=0, help="nomor kamera (bawaan: 0)")
    parser.add_argument("--video", help="pakai file video, bukan kamera")
    args = parser.parse_args()

    sumber = buka_sumber(args)
    if not sumber.isOpened():
        sys.exit(
            "Kamera/video tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera, "
            "cek izin kamera di Windows, atau coba --kamera 1."
        )

    aplikasi = Aplikasi()
    cv2.namedWindow(JENDELA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(JENDELA, 1280, 720)
    fps, sebelum = 0.0, time.monotonic()
    menunggu = None  # frame sebelumnya, deteksinya jalan selagi kamera dibaca
    try:
        while True:
            ada, frame = sumber.read()
            baru = None
            if ada:
                if not args.video:
                    frame = cv2.flip(frame, 1)  # seperti cermin
                baru = (frame, aplikasi.mulai_deteksi(frame), time.monotonic())
            elif not args.video:
                print("Gambar dari kamera terputus.")

            if menunggu:
                frame = menunggu[0]
                peringatan_hitam(frame)
                jumlah_wajah, jumlah_tangan = aplikasi.gambar(*menunggu)
                sekarang = time.monotonic()
                fps = fps * 0.9 + 0.1 / max(sekarang - sebelum, 1e-3)
                sebelum = sekarang

                bentuk = BENTUK[aplikasi.pelacak.bentuk]
                tulis(frame, f"{fps:.0f} FPS | wajah {jumlah_wajah} | tangan {jumlah_tangan} | {bentuk}", (14, 28))
                tulis(frame, "B bentuk  W wajah  T tangan  C hapus  Q keluar", (14, frame.shape[0] - 16))
                cv2.imshow(JENDELA, frame)
                if not aplikasi.tombol(cv2.waitKey(1) & 0xFF):
                    break
                if cv2.getWindowProperty(JENDELA, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if baru is None:
                break
            menunggu = baru
    finally:
        sumber.release()
        aplikasi.tutup()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
