"""Tesseract: kubus 4D (tersusun dari 8 kubus) yang berputar menembus dirinya sendiri."""

from itertools import product

import cv2
import numpy as np

PUTARAN = 0.9  # radian per detik; perbesar supaya berputar lebih cepat
CONDONG = 0.45  # dilihat sedikit dari atas supaya terlihat 3D
JARAK_4D = 1.6  # makin kecil, makin besar beda kubus luar dan dalam
LAPIS = 5  # tingkat terang garis, dari belakang (redup) ke depan (terang)

JAUH = np.array([150, 30, 120], float)  # warna BGR sisi belakang
DEKAT = np.array([255, 130, 225], float)  # warna BGR sisi depan
SUDUT = (90, 205, 255)
CAHAYA = (130, 25, 95)
ISI = (45, 5, 32)

# Mini tesseract: biru.
BIRU_JAUH = np.array([150, 50, 10], float)
BIRU_DEKAT = np.array([255, 170, 50], float)
BIRU_SUDUT = (255, 240, 190)
BIRU_CAHAYA = (170, 70, 10)
BIRU_ISI = (60, 22, 4)


def putar(titik, a, b, sudut):
    """Putar titik pada bidang sumbu a-b."""
    hasil = titik.copy()
    c, s = np.cos(sudut), np.sin(sudut)
    hasil[:, a] = titik[:, a] * c - titik[:, b] * s
    hasil[:, b] = titik[:, a] * s + titik[:, b] * c
    return hasil


class Tesseract:
    jauh, dekat, sudut, cahaya, isi = JAUH, DEKAT, SUDUT, CAHAYA, ISI

    def __init__(self):
        self.titik = np.array(list(product((-0.5, 0.5), repeat=4)))  # 16 sudut
        beda = (self.titik[:, None] != self.titik[None]).sum(axis=2)
        self.rusuk = np.argwhere(np.triu(beda == 1))  # 32 rusuk

    def proyeksi(self, waktu):
        """Titik 4D -> 3D, selalu muat di bola berjari-jari 1."""
        a = waktu * PUTARAN
        p = putar(self.titik, 0, 3, a)  # putaran 4D: kubus dalam dan luar bertukar
        p = putar(p, 0, 2, a * 0.6)
        p = p[:, :3] / (JARAK_4D - p[:, 3:]) * np.sqrt(JARAK_4D**2 - 1)
        return putar(p, 1, 2, CONDONG)

    def gambar(self, frame, pusat, sumbu, radius, waktu):
        """sumbu: arah dari tangan ke tangan, supaya miringnya ikut tangan."""
        if radius < 4:
            return
        radius = min(radius, frame.shape[0] * 0.48)
        p = self.proyeksi(waktu)
        depan = np.clip((p[:, 2] + 1) / 2, 0, 1)
        arah = np.asarray(sumbu, float) / max(np.linalg.norm(sumbu), 1e-6)
        tegak = np.array([-arah[1], arah[0]])
        xy = np.asarray(pusat) + radius * (p[:, :1] * arah + p[:, 1:2] * tegak)

        self._cahaya(frame, xy, max(radius / 45, 1))

        piksel = xy.round().astype(np.int32)
        terang = depan[self.rusuk].mean(axis=1)
        tingkat = (terang * LAPIS).astype(int).clip(0, LAPIS - 1)
        for k in range(LAPIS):
            warna = self.jauh + (self.dekat - self.jauh) * k / (LAPIS - 1)
            tebal = 1 + round(radius / 110 * k / (LAPIS - 1))
            cv2.polylines(frame, list(piksel[self.rusuk[tingkat == k]]), False,
                          warna.tolist(), tebal, cv2.LINE_AA)
        # Percikan berjalan di sepanjang tiap rusuk.
        t = ((waktu * 0.7 + np.arange(len(self.rusuk)) * 0.618) % 1)[:, None]
        percik = xy[self.rusuk[:, 0]] * (1 - t) + xy[self.rusuk[:, 1]] * t
        besar = max(radius / 45, 1.5)
        for x, y in percik.round().astype(int).tolist():
            cv2.circle(frame, (x, y), round(besar * 0.5), (255, 235, 250), -1, cv2.LINE_AA)
        for i in np.argsort(depan):
            cv2.circle(frame, piksel[i].tolist(), round(besar * (0.6 + 0.8 * depan[i])),
                       self.sudut, -1, cv2.LINE_AA)

    def _cahaya(self, frame, xy, sebar):
        """Isi tembus pandang dan cahaya, di kanvas seperempat ukuran supaya ringan."""
        tinggi, lebar = frame.shape[:2]
        tepi = sebar * 12 + 8
        x1, y1 = np.maximum(xy.min(axis=0) - tepi, 0).astype(int)
        x2, y2 = np.minimum(xy.max(axis=0) + tepi, (lebar, tinggi)).astype(int)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        kecil = np.zeros(((y2 - y1) // 4, (x2 - x1) // 4, 3), np.uint8)
        titik = ((xy - (x1, y1)) / 4).round().astype(np.int32)
        cv2.fillConvexPoly(kecil, cv2.convexHull(titik), self.isi)
        cv2.polylines(kecil, list(titik[self.rusuk]), False, self.cahaya, max(round(sebar / 2), 1))
        kabur = cv2.GaussianBlur(kecil, (0, 0), max(sebar / 2, 1))
        daerah = frame[y1:y2, x1:x2]
        cv2.add(daerah, cv2.resize(kabur, (x2 - x1, y2 - y1)), daerah)


class MiniTesseract(Tesseract):
    """Versi biru untuk satu tangan (jempol + jari tengah + jari manis)."""

    jauh, dekat, sudut, cahaya, isi = BIRU_JAUH, BIRU_DEKAT, BIRU_SUDUT, BIRU_CAHAYA, BIRU_ISI

    def gambar(self, frame, pusat, radius, waktu):
        super().gambar(frame, pusat, (1, 0), radius, waktu)
