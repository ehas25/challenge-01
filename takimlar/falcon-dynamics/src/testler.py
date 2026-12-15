"""İzleyici ve metrik için hızlı kendi kendine testler: python3 src/testler.py"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from izleyici import EksenEslemesi, Izleyici  # noqa: E402
from metrik import degerlendir  # noqa: E402
from tespit import Letterbox, coz, iou_matrisi  # noqa: E402


def test_metrik_mukemmel_ve_bos():
    gt = [np.array([[0, 10, 10, 50, 50]], dtype=np.float32), np.zeros((0, 5), dtype=np.float32)]
    iyi = [np.array([[10, 10, 50, 50, 0.9, 0]], dtype=np.float32), np.zeros((0, 6), dtype=np.float32)]
    m = degerlendir(iyi, gt, 1)
    assert abs(m["mAP50"] - 1.0) < 1e-6 and abs(m["mAP50_95"] - 1.0) < 1e-6
    kotu = [np.array([[200, 200, 240, 240, 0.9, 0]], dtype=np.float32), np.zeros((0, 6), dtype=np.float32)]
    assert degerlendir(kotu, gt, 1)["mAP50"] == 0.0


def test_izleyici_onay_ve_kayip_surekliligi():
    iz = Izleyici(640, 480, en_fazla_kayip=10)
    for k in range(5):
        iz.guncelle(np.array([[100 + 5 * k, 100, 140 + 5 * k, 130, 0.9, 0]], dtype=np.float32), 0.05)
    assert iz.izler[0].durum == "onayli"
    kimlik = iz.izler[0].kimlik
    for _ in range(3):  # tespit yok: iz tahminle sürmeli
        cikti = iz.guncelle(np.zeros((0, 6), dtype=np.float32), 0.05)
    assert cikti and cikti[0].kimlik == kimlik and cikti[0].durum == "kayip"
    cikti = iz.guncelle(np.array([[130, 100, 170, 130, 0.8, 0]], dtype=np.float32), 0.05)
    assert any(i.kimlik == kimlik and i.durum == "onayli" for i in cikti)  # aynı kimlik geri geldi


def test_imu_telafisi_kaymayi_onceden_kestirir():
    """Kamera yaw dönerken hedef görüntüde kayar; telafi ile tahmin gerçek konuma yaklaşmalı."""
    genislik, fov = 640, 120.0
    px_per_deg = genislik / fov
    for jiro in (None, (0.0, 0.0, 60.0)):  # gz = 60 dps yaw
        iz = Izleyici(genislik, 480, fov, eksen=EksenEslemesi("gz", "gx", "gy"), en_fazla_kayip=20)
        x = 400.0
        for _ in range(6):
            iz.guncelle(np.array([[x - 20, 200, x + 20, 230, 0.9, 0]], dtype=np.float32), 0.05, jiro)
            x -= 60.0 * 0.05 * px_per_deg  # gerçek kayma: yaw +60 dps -> hedef sola kayar
        cikti = iz.guncelle(np.zeros((0, 6), dtype=np.float32), 0.05, jiro)   # kayıp kare
        tahmin_x = cikti[0].merkez[0]
        hata = abs(tahmin_x - x)
        if jiro is None:
            hata_imusuz = hata
        else:
            assert hata < hata_imusuz, (hata, hata_imusuz)
    assert math.isfinite(hata)


def test_sabit_hiz_sonmez():
    """Sabit hızla hareket eden hedefin hız tahmini sıfıra sönmemeli."""
    iz = Izleyici(640, 480)
    dt = 0.05  # 20 FPS -> 100 px/sn = 5 px/kare
    for k in range(15):
        x = 100.0 + 5.0 * k
        iz.guncelle(np.array([[x, 200, x + 40, 230, 0.9, 0]], dtype=np.float32), dt)
    assert abs(iz.izler[0].hiz[0] - 100.0) < 15.0, iz.izler[0].hiz


def test_tek_kare_sahte_tespit_hayalet_olmaz():
    """Onaylanmamış 1 karelik sahte tespit, tespit kesilince kayıp kutu olarak kalmamalı."""
    iz = Izleyici(640, 480, onay_isabet=3, en_fazla_kayip=30)
    iz.guncelle(np.array([[100, 100, 140, 130, 0.6, 0]], dtype=np.float32), 0.05)
    for _ in range(3):
        gorunen = iz.guncelle(np.zeros((0, 6), dtype=np.float32), 0.05)
        assert gorunen == [], gorunen
    assert iz.izler == [], iz.izler


def test_ters_kutu_guvenligi():
    """Ters/negatif boyutlu (niceleme uç durumu) kutular elenmeli ve IoU=0 vermeli."""
    ters = np.array([[50, 50, 10, 10]], dtype=np.float32)
    normal = np.array([[10, 10, 50, 50]], dtype=np.float32)
    assert float(iou_matrisi(ters, normal)[0, 0]) == 0.0
    kutu = np.full((1, 4, 2, 2), -5.0, dtype=np.float32)  # x2 < x1, y2 < y1
    sinif = np.full((1, 1, 2, 2), 5.0, dtype=np.float32)  # yüksek skor
    cikti = coz([kutu, sinif], Letterbox(1.0, 0.0, 0.0, 64, 64), esik=0.25)
    assert len(cikti) == 0, cikti


if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f()
            print("tamam:", ad)
