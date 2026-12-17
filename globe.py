"""Globe neuron: bola titik saraf yang berputar, dengan sinyal yang mengalir."""

import cv2
import numpy as np

JUMLAH_NEURON = 170
JUMLAH_SINYAL = 45
PUTARAN = 0.8  # radian per detik; perbesar supaya berputar lebih cepat
KEMIRINGAN = 0.4  # sumbu putar dimiringkan seperti bumi
LAPIS = 6  # tingkat terang garis, dari belakang (redup) ke depan (terang)

JAUH = np.array([150, 80, 30], float)  # warna BGR sisi belakang
DEKAT = np.array([255, 215, 90], float)  # warna BGR sisi depan
SINYAL = (215, 170, 255)
CAHAYA = (130, 75, 20)


def buat_jaringan():
    """Titik tersebar rata di bola, tiap titik tersambung ke tetangga terdekat."""
    acak = np.random.default_rng(7)
    n = np.arange(JUMLAH_NEURON)
    y = 1 - 2 * (n + 0.5) / JUMLAH_NEURON
    r, sudut = np.sqrt(1 - y * y), n * np.pi * (3 - np.sqrt(5))
    titik = np.stack([r * np.cos(sudut), y, r * np.sin(sudut)], axis=1)
    titik += acak.normal(0, 0.05, titik.shape)
    titik /= np.linalg.norm(titik, axis=1, keepdims=True)
    # Sebagian neuron masuk ke dalam bola supaya terlihat berisi.
    dalam = acak.random(JUMLAH_NEURON) < 0.25
    titik[dalam] *= acak.uniform(0.35, 0.8, (dalam.sum(), 1))

    jarak = np.linalg.norm(titik[:, None] - titik[None], axis=2)
    tetangga = np.argsort(jarak, axis=1)[:, 1:5]
    garis = {tuple(sorted((i, int(j)))) for i in range(JUMLAH_NEURON) for j in tetangga[i]}
    return titik, np.array(sorted(garis))


class GlobeNeuron:
    def __init__(self):
        self.titik, self.garis = buat_jaringan()
        acak = np.random.default_rng(3)
        self.urutan = acak.permutation(len(self.garis))
        self.fase = acak.uniform(0, 50, JUMLAH_SINYAL)
        self.laju = acak.uniform(0.8, 1.8, JUMLAH_SINYAL)

    def putar(self, waktu):
        a, m = waktu * PUTARAN, KEMIRINGAN
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rz = np.array([[np.cos(m), -np.sin(m), 0], [np.sin(m), np.cos(m), 0], [0, 0, 1]])
        return self.titik @ (rz @ ry).T

    def gambar(self, frame, pusat, radius, waktu):
        """Gambar langsung di atas kamera, tanpa latar, lalu tambahkan cahaya."""
        if radius < 4:
            return
        radius = min(radius, frame.shape[0] * 0.48)
        p = self.putar(waktu)
        depan = (p[:, 2] + 1) / 2  # 0 di belakang, 1 di depan
        skala = radius * (0.88 + 0.12 * p[:, 2:])  # sedikit perspektif
        xy = np.asarray(pusat) + p[:, :2] * skala

        # Sinyal berjalan dari satu neuron ke neuron lain, lalu pindah jalur.
        maju = waktu * self.laju + self.fase
        jalur = self.urutan[(np.arange(JUMLAH_SINYAL) * 37 + maju.astype(int) * 101) % len(self.garis)]
        a, b = self.garis[jalur].T
        t = (maju % 1)[:, None]
        sinyal = xy[a] * (1 - t) + xy[b] * t

        besar = max(radius / 70, 1)
        self._cahaya(frame, pusat, radius, xy, sinyal, besar)

        piksel = xy.round().astype(np.int32)
        tingkat = (depan[self.garis].mean(axis=1) * LAPIS).astype(int).clip(0, LAPIS - 1)
        for k in range(LAPIS):
            warna = JAUH + (DEKAT - JAUH) * k / (LAPIS - 1)
            cv2.polylines(frame, list(piksel[self.garis[tingkat == k]]), False,
                          warna.tolist(), 1, cv2.LINE_AA)
        for i in np.argsort(depan):
            warna = JAUH + (DEKAT - JAUH) * depan[i]
            cv2.circle(frame, piksel[i].tolist(), round(besar * (0.5 + 1.1 * depan[i])),
                       warna.tolist(), -1, cv2.LINE_AA)
        for titik in sinyal.round().astype(int).tolist():
            cv2.circle(frame, titik, round(besar * 1.3), SINYAL, -1, cv2.LINE_AA)

    def _cahaya(self, frame, pusat, radius, xy, sinyal, besar):
        """Cahaya digambar di kanvas seperempat ukuran supaya ringan."""
        tinggi, lebar = frame.shape[:2]
        tepi = int(radius * 1.2) + 8
        x1, y1 = max(int(pusat[0]) - tepi, 0), max(int(pusat[1]) - tepi, 0)
        x2, y2 = min(int(pusat[0]) + tepi, lebar), min(int(pusat[1]) + tepi, tinggi)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        kecil = np.zeros(((y2 - y1) // 4, (x2 - x1) // 4, 3), np.uint8)
        titik = ((xy - (x1, y1)) / 4).round().astype(np.int32)
        cv2.polylines(kecil, list(titik[self.garis]), False, CAHAYA, 1)
        for x, y in ((sinyal - (x1, y1)) / 4).round().astype(int).tolist():
            cv2.circle(kecil, (x, y), max(round(besar / 3), 1), SINYAL, -1)
        kabur = cv2.GaussianBlur(kecil, (0, 0), max(radius / 90, 1))
        daerah = frame[y1:y2, x1:x2]
        cv2.add(daerah, cv2.resize(kabur, (x2 - x1, y2 - y1)), daerah)
