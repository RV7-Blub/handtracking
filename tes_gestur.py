"""Uji logika gestur dengan tangan buatan (tanpa kamera): python -m unittest"""

import unittest

import numpy as np

from gestur import PelacakGestur, segi_banyak


def tangan(x=300, y=400, buka=1.0, jari=(1,)):
    """Telapak setinggi 100 piksel; buka=0 berarti jari yang dipilih menempel."""
    l = np.zeros((21, 2))
    l[[0, 5, 9, 17]] = [(0, 0), (-30, -95), (0, -100), (40, -80)]
    l[[4, 8, 12, 16, 20]] = [(-90, -60), (-50, -190), (0, -200), (40, -190), (80, -160)]
    temu = np.array([-60, -130])
    for j in (0, *jari):
        k = 4 + 4 * j
        l[k] = temu + (l[k] - temu) * buka
    return l + (x, y)


def sepasang(celah, enam=False, lepas=None):
    """Dua tangan berhadapan, ujung jari yang sama terpisah sejauh celah piksel."""
    l = np.zeros((21, 2))
    l[[0, 5, 9, 17]] = [(-160, 60), (-80, 0), (-70, 30), (-75, 80)]
    l[[4, 8, 12, 16, 20]] = [(0, -50), (0, -10), (0, 20), (0, 50), (0, 80)]
    if enam:  # manis dan kelingking dilipat, jauh dari pasangannya
        l[[16, 20], 0] = -45
    if lepas is not None:  # satu ujung jari saja yang terpisah
        l[lepas, 0] = -45
    kanan = l * (-1, 1)
    return l + (640 - celah / 2, 360), kanan + (640 + celah / 2, 360)


class TesGestur(unittest.TestCase):
    def setUp(self):
        self.p, self.t = PelacakGestur(), 0.0

    def jalan(self, *tangan2, ulang=12):
        for _ in range(ulang):
            self.t += 0.033
            self.p.perbarui(tangan2, self.t)
        return self.p.objek()

    def test_tangan_terbuka_tidak_membuat_objek(self):
        self.assertEqual(self.jalan(tangan()), [])

    def test_cubit_lalu_buka_sudut_di_ujung_jari(self):
        self.jalan(tangan(buka=0))
        for bentuk, n in enumerate((4, 3, 6)):
            self.p.bentuk = bentuk
            ((poligon, _, _),) = self.jalan(tangan())
            self.assertEqual(len(poligon), n)
            for ujung in tangan()[[4, 8]]:
                self.assertLess(np.linalg.norm(poligon - ujung, axis=1).min(), 1)

    def test_jumlah_jari_menentukan_jumlah_sudut(self):
        for jari in ((1, 2), (1, 2, 3), (1, 2, 3, 4)):
            self.jalan(tangan(buka=0, jari=jari))
            ((poligon, _, _),) = self.jalan(tangan())
            self.assertEqual(len(poligon), len(jari) + 1)

    def test_cubit_lagi_membuat_objek_baru(self):
        self.jalan(tangan(buka=0))
        lama = self.jalan(tangan())[0][2]
        self.jalan(tangan(buka=0))
        self.assertNotEqual(self.jalan(tangan())[0][2], lama)

    def test_dua_tangan_berjauhan_dua_objek(self):
        self.jalan(tangan(200, buka=0), tangan(900, buka=0))
        self.assertEqual(len(self.jalan(tangan(200), tangan(900))), 2)

    def test_dua_cubitan_bertemu_jadi_satu_objek(self):
        self.jalan(tangan(300, buka=0), tangan(390, buka=0))
        for geser in range(0, 300, 30):
            hasil = self.jalan(tangan(300 - geser), tangan(390 + geser), ulang=2)
        self.assertEqual(len(hasil), 1)
        self.assertEqual(len(hasil[0][0]), 4)
        # Satu tangan mencubit lagi: objek gabungan selesai, tinggal milik tangan itu.
        self.assertEqual(len(self.jalan(tangan(30, buka=0), tangan(660))), 1)

    def test_tangan_hilang_objek_hilang(self):
        self.jalan(tangan(buka=0))
        self.assertEqual(len(self.jalan(tangan())), 1)
        self.assertEqual(len(self.jalan(ulang=3)), 1)  # hilang sekejap: bertahan
        self.assertEqual(self.jalan(ulang=15), [])

    def test_sepuluh_jari_memanggil_globe(self):
        g = self.p.globe
        self.jalan(*sepasang(300))
        self.assertEqual((g.status, g.radius), ("diam", 0))  # belum menempel
        self.jalan(*sepasang(5))
        self.assertEqual(g.status, "siap")
        self.assertEqual(self.jalan(*sepasang(400), ulang=40), [])
        self.assertEqual(g.status, "terbuka")
        np.testing.assert_allclose(g.pusat, (640, 378), atol=2)
        self.assertAlmostEqual(g.radius, 180, delta=3)
        self.jalan(*sepasang(5), ulang=40)  # ditempel lagi: menutup
        self.assertEqual(g.status, "siap")
        self.assertLess(g.radius, 1)

    def test_globe_bertahan_sebentar_saat_tangan_hilang(self):
        g = self.p.globe
        self.jalan(*sepasang(5))
        self.jalan(sepasang(5)[0], ulang=20)  # satu tangan tertutup sebentar
        self.jalan(*sepasang(400), ulang=40)
        self.assertEqual(g.status, "terbuka")
        self.jalan(ulang=80)
        self.assertEqual(g.status, "diam")
        self.assertLess(g.radius, 1)

    def test_globe_tidak_terpicu_salah(self):
        kiri, _ = sepasang(5)
        self.jalan(kiri, kiri + 3)  # satu tangan terdeteksi dobel
        self.assertEqual(self.p.globe.status, "diam")
        self.jalan(*sepasang(5), ulang=2)  # cuma berpapasan
        self.jalan(*sepasang(400))
        self.assertEqual(self.p.globe.status, "diam")

    def test_enam_jari_memanggil_tabung(self):
        g = self.p.globe
        self.jalan(*sepasang(5, enam=True))
        self.assertEqual((g.status, g.jenis, len(g.ujung)), ("siap", "tabung", 6))
        self.assertEqual(self.jalan(*sepasang(400, enam=True), ulang=40), [])
        self.assertEqual((g.status, g.jenis), ("terbuka", "tabung"))
        self.assertAlmostEqual(g.radius, 168, delta=3)
        self.assertAlmostEqual(abs(g.sumbu[0]), 400, delta=3)
        arah = g.sumbu.copy()
        self.jalan(*sepasang(400, enam=True)[::-1])  # urutan deteksi tertukar
        np.testing.assert_allclose(g.sumbu, arah, atol=3)
        self.jalan(*sepasang(5, enam=True), ulang=40)  # ditempel lagi: menutup
        self.assertEqual(g.status, "siap")
        self.assertLess(g.radius, 1)

    def test_enam_jari_lanjut_sepuluh_jadi_globe(self):
        self.jalan(*sepasang(5, enam=True))
        self.jalan(*sepasang(5))
        self.jalan(*sepasang(400), ulang=40)
        g = self.p.globe
        self.assertEqual((g.status, g.jenis), ("terbuka", "globe"))

    def test_delapan_jari_memanggil_tesseract(self):
        for lepas in (4, 20):  # jempol atau kelingking yang terpisah
            self.setUp()
            g = self.p.globe
            self.jalan(*sepasang(5, lepas=lepas))
            self.assertEqual((g.status, g.jenis, len(g.ujung)), ("siap", "tesseract", 8))
            self.assertEqual(self.jalan(*sepasang(400, lepas=lepas), ulang=40), [])
            self.assertEqual((g.status, g.jenis), ("terbuka", "tesseract"))
            self.assertAlmostEqual(g.radius, 180, delta=3)
            self.jalan(*sepasang(5, lepas=lepas), ulang=40)
            self.assertLess(g.radius, 1)

    def test_jari_lepas_satu_per_satu_tidak_mengganti_objek(self):
        for lepas in (4, 20):
            self.setUp()
            self.jalan(*sepasang(5))
            self.jalan(*sepasang(5, lepas=lepas), ulang=10)  # satu jari lepas duluan
            self.jalan(*sepasang(400))
            self.assertEqual(self.p.globe.jenis, "globe")

    def test_delapan_jari_lanjut_sepuluh_jadi_globe(self):
        self.jalan(*sepasang(5, lepas=20))
        self.jalan(*sepasang(5))
        self.assertEqual(self.p.globe.jenis, "globe")

    def test_ditahan_lama_boleh_ganti_ke_delapan(self):
        self.jalan(*sepasang(5))
        self.jalan(*sepasang(5, lepas=20), ulang=30)
        self.assertEqual(self.p.globe.jenis, "tesseract")

    def test_hapus(self):
        self.jalan(tangan(buka=0))
        self.jalan(tangan())
        self.p.hapus_semua()
        self.assertEqual(self.jalan(tangan()), [])

    def test_persegi_sisinya_sama(self):
        p = segi_banyak((0, 0), (10, 10), "persegi")
        sisi = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
        np.testing.assert_allclose(sisi, 10)


if __name__ == "__main__":
    unittest.main()
