"""Lingkaran mantra oranye (5 jari) dan sihir lite hijau (jempol + kelingking)."""

import cv2
import numpy as np

PUTARAN = 0.7  # radian per detik; perbesar supaya berputar lebih cepat
JUMLAH_PERCIK = 70

ORANYE = (40, 140, 255)  # warna BGR
TERANG = (150, 220, 255)
CAHAYA = (10, 75, 190)
ISI = (4, 22, 55)

HIJAU = (90, 215, 60)
HIJAU_TERANG = (190, 255, 170)


def polar(jari2, sudut):
    return np.stack([jari2 * np.cos(sudut), jari2 * np.sin(sudut)], axis=-1)


def lingkaran(jari2, pusat=(0, 0), n=72):
    return polar(jari2, np.linspace(0, 2 * np.pi, n + 1)) + pusat


def bintang(n, lompat, jari2, geser=0.0):
    """Garis antar titik di lingkaran, tiap kali melompat beberapa titik."""
    a = 2 * np.pi * np.arange(n) / n + geser
    return [polar(jari2, np.array([x, x + 2 * np.pi * lompat / n])) for x in a]


def aksara():
    """Huruf mantra karangan di antara dua cincin luar."""
    acak = np.random.default_rng(11)
    hasil = []
    for a in 2 * np.pi * np.arange(32) / 32:
        for _ in range(2):
            n = acak.integers(2, 5)
            hasil.append(polar(acak.uniform(0.87, 0.96, n), a + acak.uniform(-0.06, 0.06, n)))
    return hasil


def buat_lapisan():
    """Daftar (garis-garis, kecepatan putar, warna, tebal); jari-jari terluar = 1."""
    delapan = 2 * np.pi * np.arange(8) / 8
    enam = 2 * np.pi * np.arange(6) / 6
    jari_jari = [np.stack([polar(0.30, a), polar(0.44, a)]) for a in 2 * np.pi * np.arange(24) / 24]
    return [
        ([lingkaran(1), lingkaran(0.83)], 0.0, TERANG, 2),
        (aksara(), 1.0, ORANYE, 1),
        # Dua persegi bersilangan, dengan lingkaran kecil di tiap sudut.
        (bintang(8, 2, 0.83) + [lingkaran(0.06, polar(0.83, a), 16) for a in delapan], -0.8, TERANG, 2),
        (bintang(8, 3, 0.77), 0.6, ORANYE, 1),
        ([lingkaran(0.56), lingkaran(0.46)], 0.0, ORANYE, 2),
        # Dua segitiga bersilangan di tengah.
        (bintang(6, 2, 0.46) + [lingkaran(0.04, polar(0.51, a), 12) for a in enam], 1.5, TERANG, 1),
        ([lingkaran(0.28), lingkaran(0.10)] + jari_jari + bintang(4, 1, 0.28), -2.0, ORANYE, 1),
    ]


def buat_lapisan_lite():
    """Lebih sederhana: satu cincin, segitiga, dan mata di tengah."""
    detik = [np.stack([polar(0.90, a), polar(0.97, a)]) for a in 2 * np.pi * np.arange(24) / 24]
    x = np.linspace(-1, 1, 25)
    kelopak = np.stack([0.40 * x, 0.20 * (1 - x * x)], axis=1)
    return [
        ([lingkaran(1)], 0.0, HIJAU_TERANG, 2),
        (detik, -0.5, HIJAU, 1),
        (bintang(3, 1, 0.88) + [lingkaran(0.05, g[0], 12) for g in bintang(3, 1, 0.88)],
         1.0, HIJAU_TERANG, 2),
        (bintang(4, 1, 0.62), -1.2, HIJAU, 1),
        ([lingkaran(0.44)], 0.0, HIJAU, 1),
        ([kelopak, kelopak * (1, -1), lingkaran(0.12)], 0.0, HIJAU_TERANG, 1),
    ]


class LingkaranMantra:
    warna, terang, cahaya, isi = ORANYE, TERANG, CAHAYA, ISI
    jumlah_percik = JUMLAH_PERCIK
    buat_lapisan = staticmethod(buat_lapisan)

    def __init__(self):
        self.lapisan = self.buat_lapisan()
        acak = np.random.default_rng(4)
        self.sudut = acak.uniform(0, 2 * np.pi, self.jumlah_percik)
        self.fase = acak.uniform(0, 1, self.jumlah_percik)
        self.laju = acak.uniform(0.9, 2.0, self.jumlah_percik)
        self.lempar = acak.uniform(0.1, 0.5, self.jumlah_percik)

    def _percik(self, umur, nomor):
        """Percikan terlempar searah putaran cincin, lalu jatuh."""
        a = self.sudut + nomor * 2.4  # titik lahir berpindah tiap percikan baru
        arah = polar(1, a) * 0.45 + polar(1, a + np.pi / 2)
        posisi = polar(1, a) + arah * (self.lempar * umur)[:, None]
        posisi[:, 1] += 0.25 * umur**2
        return posisi

    def gambar(self, frame, pusat, radius, waktu):
        if radius < 4:
            return
        pusat = np.asarray(pusat, float)
        gambar = []
        for garis, laju, warna, tebal in self.lapisan:
            a = waktu * PUTARAN * laju
            putar = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            gambar.append(([g @ putar * radius + pusat for g in garis], warna, tebal))

        maju = waktu * self.laju + self.fase
        umur, nomor = maju % 1, maju.astype(int)
        kepala = self._percik(umur, nomor) * radius + pusat
        ekor = self._percik(np.maximum(umur - 0.12, 0), nomor) * radius + pusat
        percik = np.stack([ekor, kepala], axis=1)

        self._cahaya(frame, pusat, radius, gambar, percik)
        for garis, warna, tebal in gambar:
            # Saat masih kecil garisnya tipis supaya tidak menggumpal.
            tebal = tebal if radius > 90 else 1
            cv2.polylines(frame, [g.round().astype(np.int32) for g in garis], False,
                          warna, tebal, cv2.LINE_AA)
        for p, u in zip(percik.round().astype(np.int32), umur):
            cv2.polylines(frame, [p], False, self.terang if u < 0.5 else self.warna,
                          2 if u < 0.6 and radius > 90 else 1, cv2.LINE_AA)

    def _cahaya(self, frame, pusat, radius, gambar, percik):
        """Cahaya digambar di kanvas seperempat ukuran supaya ringan."""
        tinggi, lebar = frame.shape[:2]
        tepi = radius * 1.7 + 8
        x1, y1 = np.maximum(pusat - tepi, 0).astype(int)
        x2, y2 = np.minimum(pusat + tepi, (lebar, tinggi)).astype(int)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        kecil = np.zeros(((y2 - y1) // 4, (x2 - x1) // 4, 3), np.uint8)

        def ke_kecil(titik):
            return ((titik - (x1, y1)) / 4).round().astype(np.int32)

        cv2.fillPoly(kecil, [ke_kecil(gambar[0][0][0])], self.isi)
        for garis, _, tebal in gambar:
            if tebal > 1:  # cukup garis utama yang bercahaya
                cv2.polylines(kecil, [ke_kecil(g) for g in garis], False, self.cahaya, 1)
        cv2.polylines(kecil, [ke_kecil(gambar[0][0][0])], False, self.warna, 2)
        cv2.polylines(kecil, list(ke_kecil(percik)), False, self.warna, 1)
        kabur = cv2.GaussianBlur(kecil, (0, 0), max(radius / 70, 1))
        daerah = frame[y1:y2, x1:x2]
        cv2.add(daerah, cv2.resize(kabur, (x2 - x1, y2 - y1)), daerah)


class SihirLite(LingkaranMantra):
    warna, terang, cahaya, isi = HIJAU, HIJAU_TERANG, (25, 130, 15), (10, 45, 6)
    jumlah_percik = 20
    buat_lapisan = staticmethod(buat_lapisan_lite)
