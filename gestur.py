"""Logika gerakan cubit-buka, 5 jari, 6 jari, 8 jari, dan 10 jari. Tidak butuh kamera, jadi bisa diuji sendiri."""

from itertools import count

import numpy as np

# Semua jarak dibagi ukuran telapak, jadi tetap berlaku saat tangan dekat/jauh.
JARAK_CUBIT = 0.26  # jari terdekat ke jempol: di bawah ini dianggap menyentuh
JARAK_JARI_LAIN = 0.21  # jari tambahan, lebih ketat biar tidak ikut tak sengaja
JARAK_LIMA = 0.33  # rata-rata jarak 4 jari ke jempol saat kelima jari menguncup
JARAK_LIMA_MAKS = 0.44  # jari terjauhnya, biasanya kelingking
JARAK_LEPAS = 0.40  # di atas ini baru dianggap terbuka (mencegah kedip)
JARAK_GABUNG = 1.2  # dua cubitan sedekat ini melebur jadi satu objek
BESAR_MANTRA = 1.6  # lingkaran mantra dibanding bukaan jari
BESAR_LITE = 1.0  # sihir lite; 1.0 = cincinnya pas di ujung jempol dan kelingking
BESAR_MINI = 1.0  # mini tesseract dibanding bukaan jari
TUNGGU_HILANG = 0.35  # detik, toleransi saat tangan sempat tidak terdeteksi

# Globe: ujung jari kiri bertemu pasangannya di tangan kanan (jempol-jempol, dst).
JARAK_SEPULUH = 0.38  # rata-rata jarak kelima pasang; perbesar kalau susah terdeteksi
JARAK_SEPULUH_MAKS = 0.65  # pasangan terjauh masih dianggap menyentuh
JARAK_BUKA_GLOBE = 0.70  # rata-rata di atas ini: tangan dibuka, globe muncul
TAHAN_SEPULUH = 0.12  # detik, supaya tangan yang cuma berpapasan tidak terhitung
TUNGGU_GLOBE = 1.2  # detik, toleransi saat tangan saling menutupi

# Tabung: cuma jempol, telunjuk, dan jari tengah yang bertemu pasangannya.
JARAK_ENAM = 0.38  # rata-rata jarak ketiga pasang; perbesar kalau susah terdeteksi
JARAK_ENAM_MAKS = 0.55  # pasangan terjauh dari ketiganya
BEDA_JARI_LAIN = 0.25  # manis dan kelingking harus lebih renggang sebanyak ini
TAHAN_ENAM = 0.25  # detik, lebih lama supaya 10 jari sempat menempel semua

# Tesseract: empat pasang bertemu, hanya jempol atau hanya kelingking yang terpisah.
JARAK_DELAPAN = 0.38  # rata-rata jarak keempat pasang; perbesar kalau susah terdeteksi
RATA_DELAPAN = 0.20  # keempatnya harus sama rapat, kalau tidak dianggap 6 jari
BEDA_SATU_JARI = 0.30  # pasangan yang terpisah harus lebih renggang sebanyak ini
TAHAN_DELAPAN = 0.25  # detik
TAHAN_TURUN = 0.6  # detik; saat tangan dibuka, jari sering lepas satu per satu

UJUNG_JARI = [4, 8, 12, 16, 20]  # jempol, telunjuk, tengah, manis, kelingking
BENTUK = ["persegi", "segitiga", "segi enam"]

_nomor_cubitan = count(1)


def segi_banyak(a, b, bentuk):
    """Bentuk beraturan dari dua titik; a dan b selalu menjadi sudutnya."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if bentuk == "segitiga":
        tegak = np.array([b[1] - a[1], a[0] - b[0]])
        return np.array([a, b, (a + b) / 2 + tegak * np.sqrt(3) / 2])
    # Persegi dan segi enam: a dan b adalah sudut yang berseberangan.
    n = 6 if bentuk == "segi enam" else 4
    pusat, jari2 = (a + b) / 2, (a - b) / 2
    sudut = 2 * np.pi * np.arange(n) / n
    tegak = np.array([-jari2[1], jari2[0]])
    return pusat + np.outer(np.cos(sudut), jari2) + np.outer(np.sin(sudut), tegak)


def urutkan_keliling(titik):
    """Urutkan titik mengelilingi pusatnya supaya garisnya tidak bersilangan."""
    titik = np.asarray(titik, float)
    d = titik - titik.mean(axis=0)
    return titik[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]


class Tangan:
    def __init__(self, landmark, waktu):
        self.status = "diam"  # diam -> cubit -> terbuka -> cubit -> ...
        self.jari = set()  # jari (selain jempol) yang ikut mencubit
        self.nomor = 0  # nomor cubitan, sekaligus penentu warna objek
        self.ujung = landmark[UJUNG_JARI].copy()
        self.perbarui(landmark, waktu)

    def perbarui(self, landmark, waktu):
        self.terakhir = waktu
        self.telapak = landmark[[0, 5, 17]].mean(axis=0)
        # Nilai terbesar dari panjang dan lebar telapak, tahan saat tangan miring.
        self.skala = max(
            np.linalg.norm(landmark[0] - landmark[9]),
            np.linalg.norm(landmark[5] - landmark[17]) * 1.3,
            1.0,
        )
        # Haluskan getaran: gerak pelan dihaluskan, gerak cepat langsung diikuti.
        baru = landmark[UJUNG_JARI]
        gerak = np.linalg.norm(baru - self.ujung, axis=1, keepdims=True) / self.skala
        self.ujung += (baru - self.ujung) * np.clip(0.4 + gerak * 4, 0.4, 1.0)

        jarak = np.linalg.norm(self.ujung[1:] - self.ujung[0], axis=1) / self.skala
        if self.status == "cubit":
            self.jari |= {i + 1 for i in range(4) if jarak[i] < JARAK_JARI_LAIN}
            if jarak.min() > JARAK_LEPAS:
                self.status = "terbuka"
        elif jarak.min() < JARAK_CUBIT:
            self.status = "cubit"
            self.nomor = next(_nomor_cubitan)
            self.jari = {int(jarak.argmin()) + 1}
        if self.status == "cubit" and jarak.mean() < JARAK_LIMA and jarak.max() < JARAK_LIMA_MAKS:
            self.jari = {1, 2, 3, 4}

    def hapus(self):
        self.status, self.jari = "diam", set()

    @property
    def sihir(self):
        """Jenis sihir dari jari yang tadi bertemu, atau None untuk objek biasa."""
        if len(self.jari) == 4:
            return "mantra"
        # Jari manis sering ikut mendekat saat kelingking menyentuh jempol.
        if self.jari in ({4}, {3, 4}):
            return "lite"
        if self.jari == {2, 3}:
            return "mini"
        return None

    @property
    def garis(self):
        """Cuma jempol dan telunjuk yang bertemu: objeknya garis, bukan bangun."""
        return self.jari == {1}

    @property
    def sudut(self):
        """Posisi ujung jari yang tadi bertemu."""
        return self.ujung[[0, *sorted(self.jari)]]


class PelacakGlobe:
    """Objek yang dipegang dua tangan: globe (10 jari), tesseract (8 jari),
    atau tabung (6 jari).

    diam -> siap (jari menempel) -> terbuka -> siap -> ...
    """

    def __init__(self):
        self.status = "diam"
        self.jenis = "globe"  # atau "tesseract" atau "tabung"
        self.jari = list(range(5))  # pasangan jari yang ikut memegang
        self.pusat = np.zeros(2)
        self.radius = 0.0  # untuk tabung: setengah panjangnya
        self.sumbu = np.zeros(2)  # dari tangan ke tangan, arah tabung
        self.gemuk = 0.4  # jari-jari tabung dibanding setengah panjangnya
        self.ujung = np.zeros((0, 2))  # ujung jari yang ikut, untuk digambar
        self.calon = None  # jenis sentuhan yang sedang ditahan
        self.mulai_sentuh = 0.0
        self.terakhir = self.waktu = 0.0

    @staticmethod
    def _jenis_sentuhan(jarak):
        """jarak: lima pasang ujung jari, dalam ukuran telapak.

        Mengembalikan (jenis objek, jari yang ikut), atau (None, []).
        """
        for lepas in (4, 0):  # kelingking atau jempol
            jari = [i for i in range(5) if i != lepas]
            rata = jarak[jari].mean()
            if (
                rata < JARAK_DELAPAN
                and jarak[jari].max() - rata < RATA_DELAPAN
                and jarak[lepas] - rata > BEDA_SATU_JARI
            ):
                return "tesseract", jari
        tiga, lain = jarak[:3], jarak[3:]
        if (
            tiga.mean() < JARAK_ENAM
            and tiga.max() < JARAK_ENAM_MAKS
            and lain.mean() - tiga.mean() > BEDA_JARI_LAIN
        ):
            return "tabung", [0, 1, 2]
        if jarak.mean() < JARAK_SEPULUH and jarak.max() < JARAK_SEPULUH_MAKS:
            return "globe", list(range(5))
        return None, []

    def perbarui(self, tangan, waktu):
        # Kecepatan animasi sama di FPS berapa pun.
        halus = 1 - np.exp(-12 * min(max(waktu - self.waktu, 0), 0.2))
        self.waktu = waktu
        target = self.radius if self.status == "terbuka" else 0.0
        # Hanya tangan yang terlihat di frame ini, bukan sisa posisi lama.
        tangan = [t for t in tangan if t.terakhir == waktu]
        if len(tangan) == 2:
            a, b = tangan
            skala = (a.skala + b.skala) / 2
            jarak = np.linalg.norm(a.ujung - b.ujung, axis=1) / skala
            # Telapak harus terpisah: kadang satu tangan terdeteksi dobel.
            terpisah = np.linalg.norm(a.telapak - b.telapak) / skala > 0.5
            menempel, jari = self._jenis_sentuhan(jarak) if terpisah else (None, [])
            if menempel != self.calon:
                self.calon, self.mulai_sentuh = menempel, waktu
            tahan = {"tabung": TAHAN_ENAM, "tesseract": TAHAN_DELAPAN}.get(menempel, TAHAN_SEPULUH)
            if self.status == "siap" and len(jari) < len(self.jari):
                tahan = TAHAN_TURUN
            if menempel and waktu - self.mulai_sentuh >= tahan:
                self.status, self.jenis, self.jari = "siap", menempel, jari
            if self.status == "siap" and not menempel and jarak[self.jari].mean() > JARAK_BUKA_GLOBE:
                self.status = "terbuka"
            self.terakhir = waktu
            kiri, kanan = a.ujung[self.jari], b.ujung[self.jari]
            self.ujung = np.vstack([kiri, kanan])
            if self.status == "terbuka":
                tengah = self.ujung.mean(axis=0)
                sumbu = kanan.mean(axis=0) - kiri.mean(axis=0)
                if sumbu @ self.sumbu < 0:  # urutan tangan tertukar: jangan ikut terbalik
                    sumbu = -sumbu
                # Muncul langsung di antara tangan, setelah itu mengikuti halus.
                ikut = 1.0 if self.radius < 4 else halus
                self.pusat = self.pusat + (tengah - self.pusat) * ikut
                self.sumbu = self.sumbu + (sumbu - self.sumbu) * ikut
                if self.jenis == "tabung":
                    target = np.linalg.norm(sumbu) * 0.42
                    # Jari direnggangkan: tabung makin gemuk.
                    renggang = np.mean([
                        np.linalg.norm(u - u.mean(axis=0), axis=1).mean() for u in (kiri, kanan)
                    ])
                    gemuk = np.clip(renggang / max(target, 1), 0.35, 0.7)
                    self.gemuk += (gemuk - self.gemuk) * ikut
                else:
                    target = jarak[self.jari].mean() * skala * 0.45
            else:
                target = 0.0
        else:
            self.calon = None
            if waktu - self.terakhir > TUNGGU_GLOBE:
                self.status, target = "diam", 0.0
        self.radius += (target - self.radius) * halus

    def tutup(self):
        self.status, self.calon = "diam", None


class PelacakGestur:
    def __init__(self):
        self.tangan = []
        self.gabungan = None  # (tangan, tangan, nomor, nomor)
        self.bentuk = 0
        self.globe = PelacakGlobe()

    def perbarui(self, daftar_landmark, waktu):
        """daftar_landmark: daftar array (21, 2) dalam piksel, satu per tangan."""
        baru = [np.asarray(l, float) for l in daftar_landmark]
        # Cocokkan dengan tangan di frame sebelumnya, mulai dari yang terdekat.
        pasangan = sorted(
            (np.linalg.norm(l[[0, 5, 17]].mean(axis=0) - t.telapak) / t.skala, i, j)
            for i, l in enumerate(baru)
            for j, t in enumerate(self.tangan)
        )
        dipakai_i, dipakai_j = set(), set()
        for jarak, i, j in pasangan:
            if jarak < 2.5 and i not in dipakai_i and j not in dipakai_j:
                self.tangan[j].perbarui(baru[i], waktu)
                dipakai_i.add(i)
                dipakai_j.add(j)
        self.tangan = [t for t in self.tangan if waktu - t.terakhir <= TUNGGU_HILANG]
        self.tangan += [Tangan(l, waktu) for i, l in enumerate(baru) if i not in dipakai_i]
        self.globe.perbarui(self.tangan, waktu)
        if self.globe.status == "diam":
            self._perbarui_gabungan()
        else:  # selama memegang objek dua tangan, cubitan tidak membuat objek
            self._hapus_objek()

    def _perbarui_gabungan(self):
        if self.gabungan:
            a, b, na, nb = self.gabungan
            utuh = a in self.tangan and b in self.tangan
            if utuh and (a.nomor, b.nomor) == (na, nb) and not (a.sihir or b.sihir):
                return
            # Salah satu tangan mencubit lagi, hilang, atau jadi sihir: objek gabungan selesai.
            # Kalau cuma satu tangan yang hilang, garis di tangan satunya tetap ada.
            for t, n in ((a, na), (b, nb)):
                if t.nomor == n and not t.sihir and (utuh or not t.garis):
                    t.hapus()
            self.gabungan = None
        cubit = [t for t in self.tangan if t.status == "cubit" and not t.sihir]
        if len(cubit) >= 2:
            a, b = cubit[:2]
            jarak = np.linalg.norm(a.sudut.mean(axis=0) - b.sudut.mean(axis=0))
            if jarak < JARAK_GABUNG * (a.skala + b.skala) / 2:
                self.gabungan = (a, b, a.nomor, b.nomor)
                return
        # Garis di kedua tangan menyatu jadi segi empat, sejauh apa pun jaraknya.
        # Tunggu terbuka dulu: selagi mencubit, jari lain masih bisa ikut menempel.
        garis = [t for t in self.tangan if t.status == "terbuka" and t.garis]
        if len(garis) == 2:
            a, b = garis
            self.gabungan = (a, b, a.nomor, b.nomor)

    def hapus_semua(self):
        self.globe.tutup()
        self._hapus_objek()

    def _hapus_objek(self):
        self.gabungan = None
        for t in self.tangan:
            t.hapus()

    def mantra(self, jenis="mantra"):
        """Daftar (pusat, radius, ujung jari, masih menempel); jenis: "mantra", "lite", atau "mini"."""
        hasil = []
        for t in self.tangan:
            if t.sihir == jenis:
                jari, besar = {
                    "mantra": ([0, 1, 2, 3, 4], BESAR_MANTRA),
                    "lite": ([0, 4], BESAR_LITE),
                    "mini": ([0, 2, 3], BESAR_MINI),
                }[jenis]
                ujung = t.ujung[jari]
                pusat = ujung.mean(axis=0)
                radius = np.linalg.norm(ujung - pusat, axis=1).mean() * besar
                hasil.append((pusat, radius, ujung, t.status == "cubit"))
        return hasil

    def objek(self):
        """Daftar (titik poligon, titik ujung jari, nomor warna); dua titik berarti garis."""
        if self.gabungan:
            a, b, nomor, _ = self.gabungan
            ujung = np.vstack([a.sudut, b.sudut])
            return [(urutkan_keliling(ujung), ujung, nomor)]
        hasil = []
        for t in self.tangan:
            if t.jari and not t.sihir:
                ujung = t.sudut
                if t.garis:
                    poligon = ujung
                elif len(ujung) == 2:
                    poligon = segi_banyak(*ujung, BENTUK[self.bentuk])
                else:
                    poligon = urutkan_keliling(ujung)
                hasil.append((poligon, ujung, t.nomor))
        return hasil
