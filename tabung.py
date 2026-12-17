"""Hologram tabung: rangka silinder yang berputar, dengan spiral dan cincin pemindai."""

import cv2
import numpy as np

PUTARAN = 1.6  # radian per detik; perbesar supaya berputar lebih cepat
CONDONG = 0.38  # tabung condong ke kamera supaya lingkaran ujungnya terlihat
JUMLAH_TIANG = 14
JUMLAH_PARTIKEL = 40
LAPIS = 5  # tingkat terang garis, dari belakang (redup) ke depan (terang)

JAUH = np.array([105, 70, 10], float)  # warna BGR sisi belakang
DEKAT = np.array([255, 240, 110], float)  # warna BGR sisi depan
TERANG = (255, 255, 215)
CAHAYA = (120, 85, 10)
ISI = (90, 60, 0)

KELILING = np.linspace(0, 2 * np.pi, 49)


def lingkar(tinggi, jari2=1.0, sudut=KELILING):
    """Titik di permukaan tabung; tinggi dari -1 (satu ujung) sampai 1 (ujung lain)."""
    sudut = np.asarray(sudut, float)
    tinggi = np.broadcast_to(tinggi, sudut.shape)
    return np.stack([jari2 * np.cos(sudut), tinggi, jari2 * np.sin(sudut)], axis=1)


def ruas(titik):
    """Ubah deretan titik menjadi ruas garis (n, 2, 3)."""
    return np.stack([titik[:-1], titik[1:]], axis=1)


def buat_rangka():
    cincin = [ruas(lingkar(t)) for t in (-1, -0.5, 0, 0.5, 1)]
    cincin += [ruas(lingkar(t, 0.72)) for t in (-1, 1)]
    tiang = [
        ruas(lingkar(np.linspace(-1, 1, 5), sudut=np.full(5, s)))
        for s in np.arange(JUMLAH_TIANG) * 2 * np.pi / JUMLAH_TIANG
    ]
    return np.concatenate(cincin + tiang)


def buat_spiral():
    """Dua spiral di dalam tabung, supaya arah putarannya jelas terlihat."""
    t = np.linspace(-1, 1, 61)
    return np.concatenate([ruas(lingkar(t, 0.5, t * 2 * np.pi + s)) for s in (0, np.pi)])


def buat_mahkota():
    """Cincin putus-putus di luar kedua ujung, berputar berlawanan arah."""
    mulai = np.arange(12) * np.pi / 6
    return np.concatenate([
        ruas(lingkar(t, 1.18, np.linspace(s, s + 0.3, 4))) for t in (-1, 1) for s in mulai
    ])


class HologramTabung:
    def __init__(self):
        self.rangka, self.spiral, self.mahkota = buat_rangka(), buat_spiral(), buat_mahkota()
        acak = np.random.default_rng(5)
        self.p_sudut = acak.uniform(0, 2 * np.pi, JUMLAH_PARTIKEL)
        self.p_jari2 = acak.uniform(0.15, 0.9, JUMLAH_PARTIKEL)
        self.p_tinggi = acak.uniform(0, 2, JUMLAH_PARTIKEL)
        self.p_laju = acak.uniform(0.2, 0.7, JUMLAH_PARTIKEL)

    def gambar(self, frame, pusat, sumbu, panjang, jari2, waktu):
        """sumbu: arah tabung di layar; panjang: setengah panjang tabung (piksel)."""
        if panjang < 4:
            return
        pusat = np.asarray(pusat, float)
        arah = np.asarray(sumbu, float) / max(np.linalg.norm(sumbu), 1e-6)
        samping = np.array([-arah[1], arah[0]])

        def proyeksi(titik, putar):
            """Titik tabung -> (posisi piksel, kedekatan 0..1)."""
            c, s = np.cos(putar), np.sin(putar)
            x = (titik[..., 0] * c + titik[..., 2] * s) * jari2
            z = (titik[..., 2] * c - titik[..., 0] * s) * jari2
            y = titik[..., 1] * panjang
            dalam = z * np.cos(CONDONG) - y * np.sin(CONDONG)
            y = y * np.cos(CONDONG) + z * np.sin(CONDONG)
            skala = 1 + 0.12 * dalam / (panjang + jari2)  # sedikit perspektif
            xy = pusat + (x * skala)[..., None] * samping + (y * skala)[..., None] * arah
            # Terang ditentukan sisi depan/belakang tabung, bukan ujungnya.
            return xy, np.clip((z / jari2 + 1) / 2, 0, 1)

        a = waktu * PUTARAN
        semua = [proyeksi(self.rangka, a), proyeksi(self.spiral, a), proyeksi(self.mahkota, -a * 0.6)]
        garis = np.concatenate([g for g, _ in semua])
        depan = np.concatenate([d for _, d in semua]).mean(axis=1)

        # Cincin pemindai naik turun, partikel melayang dari ujung ke ujung.
        pindai, _ = proyeksi(lingkar(np.sin(waktu * 1.7) * 0.95), a)
        tinggi = (self.p_tinggi + waktu * self.p_laju) % 2 - 1
        partikel, p_depan = proyeksi(lingkar(tinggi, self.p_jari2, self.p_sudut), a)

        self._cahaya(frame, garis, pindai, max(panjang / 60, 1))

        piksel = garis.round().astype(np.int32)
        tingkat = (depan * LAPIS).astype(int).clip(0, LAPIS - 1)
        for k in range(LAPIS):
            warna = JAUH + (DEKAT - JAUH) * k / (LAPIS - 1)
            cv2.polylines(frame, list(piksel[tingkat == k]), False, warna.tolist(), 1, cv2.LINE_AA)
        cv2.polylines(frame, [pindai.round().astype(np.int32)], True, TERANG, 2, cv2.LINE_AA)
        besar = max(panjang / 90, 1)
        for (x, y), d in zip(partikel.round().astype(int).tolist(), p_depan):
            cv2.circle(frame, (x, y), round(besar * (0.6 + d)), TERANG, -1, cv2.LINE_AA)

    def _cahaya(self, frame, garis, pindai, sebar):
        """Isi tembus pandang dan cahaya, di kanvas seperempat ukuran supaya ringan."""
        tinggi, lebar = frame.shape[:2]
        tepi = sebar * 12 + 8
        x1, y1 = np.maximum(garis.min(axis=(0, 1)) - tepi, 0).astype(int)
        x2, y2 = np.minimum(garis.max(axis=(0, 1)) + tepi, (lebar, tinggi)).astype(int)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        kecil = np.zeros(((y2 - y1) // 4, (x2 - x1) // 4, 3), np.uint8)
        titik = ((garis - (x1, y1)) / 4).round().astype(np.int32)
        badan = titik[: len(self.rangka)].reshape(-1, 1, 2)
        cv2.fillConvexPoly(kecil, cv2.convexHull(badan), ISI)
        cv2.polylines(kecil, list(titik), False, CAHAYA, 1)
        cv2.polylines(kecil, [((pindai - (x1, y1)) / 4).round().astype(np.int32)], True, TERANG, 1)
        kabur = cv2.GaussianBlur(kecil, (0, 0), sebar)
        daerah = frame[y1:y2, x1:x2]
        cv2.add(daerah, cv2.resize(kabur, (x2 - x1, y2 - y1)), daerah)
