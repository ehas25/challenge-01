"""Hafif çok-hedefli izleyici + IMU (jiroskop) ile kamera hareketi telafisi.

Amaç: tespitçi bir karede hedefi kaçırdığında (kısmi örtülme, bulanıklık, kameranın hızlı dönmesi)
izi sürdürmek. Kamera döndüğünde görüntüdeki hedef konumu, hedef hareket etmeden de kayar. IMU'nun
jiroskop okuması bu kaymayı önceden kestirmek için kullanılır ("ego-hareket telafisi"):

    dx ≈ -wy * dt * px_per_rad_x      (yaw  : kameranın dikey ekseni etrafında)
    dy ≈ +wx * dt * px_per_rad_y      (pitch: kameranın yatay ekseni etrafında)
    roll: iz konumu görüntü merkezi etrafında -wz*dt kadar döndürülür

Eksen eşlemesi ve işaretler kameranın karta montaj şekline bağlıdır; `EksenEslemesi` ile ayarlanır.

Bu modül yalnızca görüntüdeki iz durumunu (konum/hız/kimlik) üretir; herhangi bir kontrol komutu üretmez.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from tespit import iou_matrisi


@dataclass
class EksenEslemesi:
    """Jiroskop eksenlerinin kamera eksenlerine eşlenmesi (derece/sn cinsinden okuma beklenir).

    yaw/pitch/roll: hangi jiroskop ekseninin ('gx','gy','gz') hangi kamera dönüşüne karşılık geldiği;
    başına '-' eklenirse işaret çevrilir (ör. '-gz').
    """
    yaw: str = "gz"
    pitch: str = "gx"
    roll: str = "gy"

    def oku(self, gx: float, gy: float, gz: float) -> tuple[float, float, float]:
        d = {"gx": gx, "gy": gy, "gz": gz}

        def al(ad: str) -> float:
            return -d[ad[1:]] if ad.startswith("-") else d[ad]

        return al(self.yaw), al(self.pitch), al(self.roll)


@dataclass
class Iz:
    kimlik: int
    kutu: np.ndarray            # x1,y1,x2,y2
    skor: float
    hiz: np.ndarray = field(default_factory=lambda: np.zeros(2))   # piksel/sn (cx, cy)
    isabet: int = 1
    kayip: int = 0               # üst üste tespit alamadığı kare sayısı
    yas: int = 1
    durum: str = "aday"          # aday | onayli | kayip

    @property
    def merkez(self) -> np.ndarray:
        return np.array([(self.kutu[0] + self.kutu[2]) / 2, (self.kutu[1] + self.kutu[3]) / 2])

    @property
    def boyut(self) -> np.ndarray:
        return np.array([self.kutu[2] - self.kutu[0], self.kutu[3] - self.kutu[1]])


class Izleyici:
    def __init__(self, goruntu_w: int, goruntu_h: int, yatay_gorus_acisi_der: float = 120.0,
                 eslesme_iou: float = 0.15, eslesme_mesafe_orani: float = 2.5, onay_isabet: int = 3,
                 en_fazla_kayip: int = 30, hiz_katsayisi: float = 0.6, eksen: EksenEslemesi | None = None):
        self.w, self.h = goruntu_w, goruntu_h
        # Küçük açı yaklaşımı: balık gözü için yaklaşık; piksel/radyan = genişlik / görüş açısı
        self.px_rad_x = goruntu_w / math.radians(yatay_gorus_acisi_der)
        self.px_rad_y = self.px_rad_x
        self.eslesme_iou = eslesme_iou
        self.eslesme_mesafe_orani = eslesme_mesafe_orani
        self.onay_isabet = onay_isabet
        self.en_fazla_kayip = en_fazla_kayip
        self.hiz_katsayisi = hiz_katsayisi
        self.eksen = eksen or EksenEslemesi()
        self.izler: list[Iz] = []
        self._sonraki = 1

    # -- ego-hareket telafisi -------------------------------------------------
    def ego_kayma(self, jiro_dps: tuple[float, float, float] | None, dt: float):
        """Jiroskop (gx,gy,gz derece/sn) -> (dx, dy, roll_radyan)."""
        if jiro_dps is None:
            return 0.0, 0.0, 0.0
        yaw, pitch, roll = (math.radians(v) for v in self.eksen.oku(*jiro_dps))
        return -yaw * dt * self.px_rad_x, pitch * dt * self.px_rad_y, -roll * dt

    def _oteleme(self, iz: Iz, dx: float, dy: float, roll: float) -> np.ndarray:
        """İz kutusunu (dx, dy, roll) kadar öteler ve yeni merkezi döndürür."""
        c = iz.merkez
        if roll:
            mx, my = self.w / 2, self.h / 2
            rx, ry = c[0] - mx, c[1] - my
            cr, sr = math.cos(roll), math.sin(roll)
            c = np.array([mx + rx * cr - ry * sr, my + rx * sr + ry * cr])
        c = c + np.array([dx, dy])
        b = iz.boyut / 2
        iz.kutu = np.array([c[0] - b[0], c[1] - b[1], c[0] + b[0], c[1] + b[1]])
        return c

    # -- ana adım ---------------------------------------------------------------
    def guncelle(self, tespitler: np.ndarray, dt: float, jiro_dps: tuple[float, float, float] | None = None
                 ) -> list[Iz]:
        """tespitler: [N,6]. dt: önceki kareden beri geçen saniye. Döndürür: görünür/tahmini izler."""
        dx, dy, roll = self.ego_kayma(jiro_dps, dt)
        ego_merkezler: list[np.ndarray] = []
        for iz in self.izler:  # önce IMU telafisi (referans), sonra hedef hızıyla tahmin
            ego_c = self._oteleme(iz, dx, dy, roll)
            ego_merkezler.append(ego_c)
            self._oteleme(iz, iz.hiz[0] * dt, iz.hiz[1] * dt, 0.0)
            iz.yas += 1

        kutular = tespitler[:, :4] if len(tespitler) else np.zeros((0, 4))
        eslesen_tespit: set[int] = set()
        eslesen_iz: set[int] = set()
        if self.izler and len(kutular):
            iou = iou_matrisi(np.array([i.kutu for i in self.izler]), kutular)
            merkez_iz = np.array([i.merkez for i in self.izler])
            merkez_tes = np.stack([(kutular[:, 0] + kutular[:, 2]) / 2, (kutular[:, 1] + kutular[:, 3]) / 2], axis=1)
            mesafe = np.linalg.norm(merkez_iz[:, None] - merkez_tes[None], axis=2)
            olcek = np.maximum([max(i.boyut) for i in self.izler], 8.0)[:, None] * self.eslesme_mesafe_orani
            skor = iou + np.clip(1.0 - mesafe / olcek, 0, 1) * 0.5     # IoU yetmezse yakınlık
            skor[(iou < self.eslesme_iou) & (mesafe > olcek)] = -1
            while True:
                i, j = np.unravel_index(np.argmax(skor), skor.shape)
                if skor[i, j] <= 0:
                    break
                self._ata(self.izler[i], tespitler[j], dt, ego_merkezler[i])
                eslesen_tespit.add(int(j))
                eslesen_iz.add(int(i))
                skor[i, :] = -1
                skor[:, j] = -1

        for i, iz in enumerate(self.izler):
            if i not in eslesen_iz:
                iz.kayip += 1

        for j in range(len(tespitler)):
            if j not in eslesen_tespit:
                self.izler.append(Iz(self._sonraki, tespitler[j, :4].copy(), float(tespitler[j, 4])))
                self._sonraki += 1

        yasayan = []
        for iz in self.izler:
            onayli_mi = iz.isabet >= self.onay_isabet
            if onayli_mi:
                iz.durum = "kayip" if iz.kayip > 0 else "onayli"
                if iz.kayip <= self.en_fazla_kayip:
                    yasayan.append(iz)
            else:
                iz.durum = "aday"
                if iz.kayip <= 2:
                    yasayan.append(iz)
        self.izler = yasayan
        return [i for i in self.izler if i.durum != "aday" or i.kayip == 0]

    def _ata(self, iz: Iz, tespit: np.ndarray, dt: float, ego_onceki: np.ndarray) -> None:
        yeni_kutu = tespit[:4].astype(float)
        # kutuyu yumuşat (ani boyut zıplamalarını azalt)
        iz.kutu = 0.3 * iz.kutu + 0.7 * yeni_kutu
        if dt > 0:
            # hız, IMU ile telafi edilmiş önceki merkezden ölçülür (kamera dönüşünden bağımsız)
            hiz = (iz.merkez - ego_onceki) / dt
            iz.hiz = (1 - self.hiz_katsayisi) * iz.hiz + self.hiz_katsayisi * hiz
        iz.skor = float(tespit[4])
        iz.isabet += 1
        iz.kayip = 0


def birincil_iz(izler: list[Iz]) -> Iz | None:
    """Gösterim için ana hedef: onaylı izler arasında en yüksek skor×alan."""
    adaylar = [i for i in izler if i.durum == "onayli"]
    if not adaylar:
        return None
    return max(adaylar, key=lambda i: i.skor * float(np.prod(i.boyut)))
