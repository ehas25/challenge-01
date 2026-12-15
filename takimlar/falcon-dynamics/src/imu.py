"""ICM-20948 IMU okuyucu (kart üstü, SPI: /dev/spidev0.3) ve kayıttan tekrar oynatıcı.

Harici bağımlılık gerektirmez: `spidev` modülü varsa onu, yoksa Linux `spidev` ioctl arayüzünü
doğrudan kullanır. Yalnızca jiroskop ve ivmeölçer okunur (T3 dokümanı: ±2000 dps, ±8 g).

    imu = ICM20948()            # /dev/spidev0.3
    gx, gy, gz = imu.jiroskop() # derece/sn (açılışta durağan kalibrasyonla sıfır ofseti çıkarılır)

IMU kullanılamıyorsa canlı demo IMU'suz çalışmaya devam eder (izleyici telafi uygulamaz).
"""

from __future__ import annotations

import csv
import os
import struct
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows'ta SPI yok; CSV kaydı yine de çalışsın
    fcntl = None  # type: ignore

# Kayıtlar (ICM-20948 veri sayfası)
BANK_SEL = 0x7F
B0_WHO_AM_I, B0_USER_CTRL, B0_PWR_MGMT_1, B0_PWR_MGMT_2 = 0x00, 0x03, 0x06, 0x07
B0_ACCEL_XOUT_H, B0_GYRO_XOUT_H = 0x2D, 0x33
B2_GYRO_CONFIG_1, B2_ACCEL_CONFIG = 0x01, 0x14
GYRO_DUYARLILIK = 16.4      # LSB/(derece/sn) @ ±2000 dps
ACCEL_DUYARLILIK = 4096.0   # LSB/g @ ±8 g

# linux/spi/spidev.h
SPI_IOC_WR_MODE = 0x40016B01
SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
SPI_IOC_WR_MAX_SPEED_HZ = 0x40046B04
SPI_IOC_MESSAGE_1 = 0x40206B00


class _SpiAygit:
    """spidev modülü olmadan ioctl ile SPI aktarımı."""

    def __init__(self, yol: str, hiz_hz: int = 1_000_000, mod: int = 3):
        if fcntl is None:
            raise OSError("SPI (fcntl) yalnızca Linux üzerinde kullanılabilir")
        self.fd = os.open(yol, os.O_RDWR)
        self.hiz = hiz_hz
        try:
            fcntl.ioctl(self.fd, SPI_IOC_WR_MODE, struct.pack("B", mod))
            fcntl.ioctl(self.fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("B", 8))
            fcntl.ioctl(self.fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("I", hiz_hz))
        except Exception:
            os.close(self.fd)
            raise

    def xfer2(self, veri: list[int]) -> list[int]:
        tx = bytes(veri)
        import ctypes
        tx_buf = ctypes.create_string_buffer(tx, len(tx))
        rx_buf = ctypes.create_string_buffer(len(tx))
        msg = struct.pack("=QQIIHBBBBBB", ctypes.addressof(tx_buf), ctypes.addressof(rx_buf), len(tx), self.hiz,
                          0, 8, 0, 0, 0, 0, 0)
        fcntl.ioctl(self.fd, SPI_IOC_MESSAGE_1, msg)
        return list(rx_buf.raw)

    def close(self) -> None:
        os.close(self.fd)


def _spi_ac(yol: str):
    try:
        import spidev  # type: ignore
        bus, dev = (int(x) for x in yol.replace("/dev/spidev", "").split("."))
        s = spidev.SpiDev()
        s.open(bus, dev)
        s.max_speed_hz = 1_000_000
        s.mode = 3  # T3-GEM-O1 ICM-20948 referans sürücüsü (SPI_MODE_3)
        return s
    except ImportError:
        return _SpiAygit(yol, mod=3)


class ICM20948:
    def __init__(self, aygit: str = "/dev/spidev0.3", kalibrasyon_sn: float = 1.0):
        self.spi = _spi_ac(aygit)
        self._bank = -1
        try:
            self._yaz(0, B0_PWR_MGMT_1, 0x80)           # yazılımsal sıfırlama
            self._bank = -1                              # sıfırlama banka seçimini de siler
            time.sleep(0.1)
            self._yaz(0, B0_PWR_MGMT_1, 0x01)           # uyandır, otomatik saat
            time.sleep(0.02)
            self._yaz(0, B0_USER_CTRL, 0x10)            # SPI kipinde I2C arayüzünü kapat (I2C_IF_DIS)
            self._yaz(0, B0_PWR_MGMT_2, 0x00)           # tüm eksenler açık
            kimlik = self._oku(0, B0_WHO_AM_I, 1)[0]
            if kimlik != 0xEA:
                raise RuntimeError(f"ICM-20948 bulunamadı (WHO_AM_I=0x{kimlik:02X}, beklenen 0xEA)")
            self._yaz(2, B2_GYRO_CONFIG_1, 0x01 | (3 << 1) | (3 << 3))   # ±2000 dps, DLPF 3 (~51 Hz)
            self._yaz(2, B2_ACCEL_CONFIG, 0x01 | (2 << 1) | (3 << 3))    # ±8 g, DLPF 3 (~50 Hz)
            self._banka(0)
            time.sleep(0.05)
            self.ofset = (0.0, 0.0, 0.0)
            if kalibrasyon_sn > 0:
                self.kalibre_et(kalibrasyon_sn)
        except Exception:
            self.spi.close()
            raise

    def _banka(self, b: int) -> None:
        if b != self._bank:
            self.spi.xfer2([BANK_SEL & 0x7F, b << 4])
            self._bank = b

    def _yaz(self, banka: int, reg: int, deger: int) -> None:
        self._banka(banka)
        self.spi.xfer2([reg & 0x7F, deger])

    def _oku(self, banka: int, reg: int, n: int) -> list[int]:
        self._banka(banka)
        return list(self.spi.xfer2([reg | 0x80] + [0] * n))[1:]

    @staticmethod
    def _i16(h: int, l: int) -> int:
        v = (h << 8) | l
        return v - 65536 if v & 0x8000 else v

    def _jiro_ham(self) -> tuple[float, float, float]:
        b = self._oku(0, B0_GYRO_XOUT_H, 6)
        return tuple(self._i16(b[i], b[i + 1]) / GYRO_DUYARLILIK for i in (0, 2, 4))  # type: ignore

    def kalibre_et(self, sure_sn: float) -> None:
        """Kart durağanken ortalama jiroskop değerini ofset olarak kaydeder."""
        n, toplam, bitis = 0, [0.0, 0.0, 0.0], time.time() + sure_sn
        while time.time() < bitis:
            g = self._jiro_ham()
            toplam = [t + v for t, v in zip(toplam, g)]
            n += 1
            time.sleep(0.005)
        if n:
            self.ofset = tuple(t / n for t in toplam)  # type: ignore

    def jiroskop(self) -> tuple[float, float, float]:
        g = self._jiro_ham()
        return tuple(v - o for v, o in zip(g, self.ofset))  # type: ignore

    def ivme(self) -> tuple[float, float, float]:
        b = self._oku(0, B0_ACCEL_XOUT_H, 6)
        return tuple(self._i16(b[i], b[i + 1]) / ACCEL_DUYARLILIK for i in (0, 2, 4))  # type: ignore

    def kapat(self) -> None:
        self.spi.close()


class IMUKayit:
    """Önceden kaydedilmiş IMU'yu tekrar oynatır. CSV sütunları: t,gx,gy,gz (t saniye, g derece/sn)."""

    def __init__(self, yol: str | Path):
        with open(yol, newline="", encoding="utf-8") as f:
            self.satirlar = [(float(r["t"]), float(r["gx"]), float(r["gy"]), float(r["gz"]))
                             for r in csv.DictReader(f)]
        self.t0 = time.time()
        self._i = 0

    def jiroskop(self) -> tuple[float, float, float]:
        if not self.satirlar:
            return 0.0, 0.0, 0.0
        gecen = time.time() - self.t0
        while self._i + 1 < len(self.satirlar) and self.satirlar[self._i + 1][0] <= gecen:
            self._i += 1
        _, gx, gy, gz = self.satirlar[self._i]
        return gx, gy, gz

    def kapat(self) -> None:
        pass


def imu_ac(secim: str):
    """secim: 'kapali' | 'otomatik' | 'spi:/dev/spidev0.3' | 'csv:dosya.csv'. Açılamazsa None döner."""
    if secim == "kapali":
        return None
    try:
        if secim.startswith("csv:"):
            return IMUKayit(secim[4:])
        return ICM20948(secim[4:] if secim.startswith("spi:") else "/dev/spidev0.3")
    except (OSError, RuntimeError, ImportError) as hata:
        print(f"UYARI: IMU açılamadı ({hata}); IMU'suz devam ediliyor")
        return None
