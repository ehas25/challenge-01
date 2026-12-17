#!/usr/bin/env python3
"""Canlı demo: kamera → YOLO26 tespit (hızlandırıcıda) → izleme (+IMU telafisi) → ekran/MJPEG/video.

Örnekler (kartta, root olarak ve Edge AI ortamı yüklüyken: `sudo su; source /opt/t3-edgeai-env`):
    python3 src/canli.py --kaynak /dev/video-usb-cam0 --yayin 8081          # tarayıcıdan http://<kart-ip>:8081
    python3 src/canli.py --kaynak video.mp4 --cikti demo.mp4 --imu kapali    # dosyadan çalıştır
    python3 src/canli.py --kaynak 0 --imu spi:/dev/spidev0.3 --goster        # masaüstü pencere

Bu uygulama yalnızca görüntü üzerine tespit/iz bilgisi çizer; bir uçuş/kontrol çıktısı üretmez.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from imu import imu_ac  # noqa: E402
from izleyici import EksenEslemesi, Izleyici, birincil_iz  # noqa: E402
from tespit import Tespitci, on_isle, coz  # noqa: E402

RENK = {"onayli": (0, 200, 0), "kayip": (0, 165, 255), "aday": (200, 200, 200)}


class _YenidenKullanSunucu(ThreadingHTTPServer):
    allow_reuse_address = True


class MJPEGYayin:
    def __init__(self, port: int):
        self._kare: bytes | None = None
        self._ham: np.ndarray | None = None
        self._ham_sira = 0
        self._sira = 0
        self._ham_kosul = threading.Condition()
        self._kosul = threading.Condition()
        yayin = self

        def kodlayici():
            son = 0
            while True:
                with yayin._ham_kosul:
                    yayin._ham_kosul.wait_for(lambda: yayin._ham_sira != son, timeout=1.0)
                    if yayin._ham_sira == son or yayin._ham is None:
                        continue
                    bgr = yayin._ham
                    son = yayin._ham_sira
                ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with yayin._kosul:
                        yayin._kare = jpg.tobytes()
                        yayin._sira += 1
                        yayin._kosul.notify_all()

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):  # sessiz
                pass

            def do_GET(self):
                if self.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                son_sira = 0
                try:
                    while True:
                        with yayin._kosul:
                            yayin._kosul.wait_for(lambda: yayin._sira != son_sira, timeout=1.0)
                            if yayin._sira == son_sira or yayin._kare is None:
                                continue
                            jpg = yayin._kare
                            son_sira = yayin._sira
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        threading.Thread(target=kodlayici, daemon=True).start()
        self.sunucu = _YenidenKullanSunucu(("0.0.0.0", port), Isleyici)
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    def gonder(self, bgr: np.ndarray) -> None:
        with self._ham_kosul:
            self._ham = bgr.copy()
            self._ham_sira += 1
            self._ham_kosul.notify_all()


class _KameraOkuyucu:
    """Canlı kameralarda kare okuma (USB bekleme) süresini hızlandırıcı çıkarımıyla örtüştürür."""

    def __init__(self, cap):
        self._cap = cap
        self._kare: np.ndarray | None = None
        self._ok = True
        self._kosul = threading.Condition()
        self._dur = False
        self._t = threading.Thread(target=self._dongu, daemon=True)
        self._t.start()

    def _dongu(self) -> None:
        while not self._dur:
            ok, kare = self._cap.read()
            with self._kosul:
                self._ok = ok
                if ok:
                    self._kare = kare
                self._kosul.notify_all()
            if not ok:
                break

    def oku(self, zaman_asimi: float = 5.0) -> tuple[bool, np.ndarray | None]:
        with self._kosul:
            self._kosul.wait_for(lambda: self._kare is not None or not self._ok, timeout=zaman_asimi)
            if self._kare is not None:
                kare = self._kare
                self._kare = None
                return True, kare
            return False, None

    def kapat(self) -> None:
        self._dur = True
        self._t.join(timeout=1.0)
        self._cap.release()


def kaynak_ac(kaynak: str):
    if kaynak.isdigit():
        cap = cv2.VideoCapture(int(kaynak), cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(int(kaynak))
    elif kaynak.startswith("/dev/"):
        cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(kaynak)
    if cap.isOpened() and (kaynak.isdigit() or kaynak.startswith("/dev/")):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def ciz(kare, izler, tespitler, bilgi, fps, jiro, birincil):
    if birincil is not None:
        x1, y1, x2, y2 = (int(v) for v in birincil.kutu)
        cv2.rectangle(kare, (x1, y1), (x2, y2), RENK[birincil.durum], 3)
        etiket = f"talon_uav #{birincil.kimlik} {birincil.skor:.2f}" + (" (tahmin)" if birincil.durum == "kayip" else "")
        cv2.putText(kare, etiket, (max(0, x1), max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RENK[birincil.durum], 2, cv2.LINE_AA)
    imu_yazi = f"{jiro[0]:+.1f},{jiro[1]:+.1f},{jiro[2]:+.1f} dps" if jiro is not None else "kapali"
    cv2.putText(kare, f"{bilgi.saglayici} {bilgi.girdi_w}x{bilgi.girdi_h} | {fps:4.1f} FPS | IMU: {imu_yazi}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", default="0", help="kamera no, /dev/video* ya da video dosyası")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--arka-uc", choices=["auto", "tidl", "cpu"], default=None)
    p.add_argument("--esik", type=float, default=0.25)
    p.add_argument("--imu", default="otomatik", help="kapali | otomatik | spi:/dev/spidev0.3 | csv:dosya.csv")
    p.add_argument("--gorus-acisi", type=float, default=120.0, help="yatay görüş açısı (derece)")
    p.add_argument("--eksen", default="gz,gx,gy", help="yaw,pitch,roll için jiroskop ekseni (örn. 'gz,-gx,gy')")
    p.add_argument("--yayin", type=int, default=0, help="MJPEG yayın portu (0: kapalı)")
    p.add_argument("--cikti", type=Path, default=None, help="annotasyonlu video dosyası")
    p.add_argument("--goster", action="store_true", help="cv2 penceresi (masaüstü gerekir)")
    p.add_argument("--en-fazla-kare", type=int, default=0)
    args = p.parse_args()

    tespitci = Tespitci(args.model, args.arka_uc)
    b = tespitci.bilgi
    print(f"model={tespitci.model_yolu.name} {b.girdi_w}x{b.girdi_h} saglayici={b.saglayici}", flush=True)
    tespitci.isit(5)

    cap = kaynak_ac(args.kaynak)
    if not cap.isOpened():
        print(f"HATA: kaynak açılamadı: {args.kaynak}", file=sys.stderr)
        return 2
    canli_kamera = args.kaynak.isdigit() or args.kaynak.startswith("/dev/")
    okuyucu = _KameraOkuyucu(cap) if canli_kamera else None
    ok, ilk_kare = okuyucu.oku() if okuyucu else cap.read()
    if not ok or ilk_kare is None:
        print(f"HATA: kaynaktan kare okunamadı: {args.kaynak}", file=sys.stderr)
        if okuyucu:
            okuyucu.kapat()
        else:
            cap.release()
        return 2
    h, w = ilk_kare.shape[:2]
    imu = imu_ac(args.imu)
    yaw, pitch, roll = (s.strip() for s in args.eksen.split(","))
    izleyici = Izleyici(w, h, args.gorus_acisi, eksen=EksenEslemesi(yaw, pitch, roll))
    yayin = MJPEGYayin(args.yayin) if args.yayin else None
    yazici = None
    if args.cikti:
        yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))

    onceki, fps, n = time.perf_counter(), 0.0, 0
    kare = ilk_kare
    try:
        while True:
            t_bas = time.perf_counter()
            x, lb = on_isle(kare, b.girdi_h, b.girdi_w)
            tespitler = coz(tespitci.ham(x), lb, args.esik, nms_iou=0.45)
            jiro = None
            if imu is not None:
                try:
                    jiro = imu.jiroskop()
                except OSError:
                    jiro = None
            simdi = time.perf_counter()
            dt = min(max(simdi - onceki, 1e-3), 0.25) if n else max(simdi - t_bas, 1e-3)
            onceki = simdi
            izler = izleyici.guncelle(tespitler, dt, jiro)
            anlik_fps = 1.0 / max(simdi - t_bas if n == 0 else dt, 1e-3)
            fps = 0.9 * fps + 0.1 * anlik_fps if n else anlik_fps
            ciz(kare, izler, tespitler, b, fps, jiro, birincil_iz(izler))
            if yayin:
                yayin.gonder(kare)
            if yazici:
                yazici.write(kare)
            if args.goster:
                cv2.imshow("falcon-dynamics", kare)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            n += 1
            if args.en_fazla_kare and n >= args.en_fazla_kare:
                break
            ok, kare = okuyucu.oku() if okuyucu else cap.read()
            if not ok or kare is None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if okuyucu:
            okuyucu.kapat()
        else:
            cap.release()
        if yazici:
            yazici.release()
        if imu:
            imu.kapat()
    print(f"{n} kare işlendi, ortalama {fps:.1f} FPS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
