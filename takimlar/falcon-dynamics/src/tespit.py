"""YOLO26 tespit hattı: ön işleme, ONNX Runtime çalıştırma, kafa çıktısı çözümleme.

Model, hızlandırıcıya (TIDL / C7x-MMA) uygun olsun diye YOLO26'nın NMS gerektirmeyen
"one2one" kafasının *ham evrişim çıktılarıyla* dışa aktarılır (bkz. training/onnx_aktar.py):

    kutu0, sinif0, kutu1, sinif1, kutu2, sinif2      (stride 8, 16, 32)
    kutu_i  : [1, 4,  H/s, W/s]   sol/üst/sağ/alt uzaklık (stride biriminde)
    sinif_i : [1, nc, H/s, W/s]   sigmoid öncesi sınıf logit'i

Kutu çözümleme (anchor + uzaklık), sigmoid ve en iyi-K seçimi CPU'da numpy ile yapılır.
Bu bölüm hesaplama olarak ihmal edilebilir; ağır işlem (evrişimler) hızlandırıcıdadır.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # kartta Edge AI paketiyle gelir
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

STRIDES = (8, 16, 32)
BOS_DEGER = 114  # letterbox dolgu rengi (Ultralytics ile aynı)


# --------------------------------------------------------------------------- ön işleme


@dataclass
class Letterbox:
    oran: float
    pad_x: float
    pad_y: float
    orijinal_h: int
    orijinal_w: int


def goruntu_oku(yol: str | Path) -> np.ndarray:
    """BGR uint8 görüntü okur (OpenCV yoksa Pillow ile)."""
    if cv2 is not None:
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"görüntü okunamadı: {yol}")
        return img
    from PIL import Image
    return np.asarray(Image.open(yol).convert("RGB"))[:, :, ::-1].copy()


def _boyutlandir(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    from PIL import Image
    return np.asarray(Image.fromarray(bgr[:, :, ::-1]).resize((w, h), Image.BILINEAR))[:, :, ::-1].copy()


def on_isle(bgr: np.ndarray, girdi_h: int, girdi_w: int) -> tuple[np.ndarray, Letterbox]:
    """BGR görüntüyü letterbox ile (girdi_h, girdi_w)'ye getirir; [1,3,H,W] float32, 0..1, RGB."""
    h, w = bgr.shape[:2]
    oran = min(girdi_w / w, girdi_h / h)
    yeni_w, yeni_h = int(round(w * oran)), int(round(h * oran))
    if yeni_w == girdi_w and yeni_h == girdi_h and cv2 is not None and hasattr(cv2, "dnn"):
        # En-boy oranı tam eşleştiğinde (ör. 640x480 -> 512x384) dolgu/kopya olmadan tek adımda dönüştür
        x = cv2.dnn.blobFromImage(bgr, scalefactor=1.0 / 255.0, size=(girdi_w, girdi_h), swapRB=True, crop=False)
        return x, Letterbox(oran, 0.0, 0.0, h, w)
    if (yeni_w, yeni_h) != (w, h):
        bgr = _boyutlandir(bgr, yeni_w, yeni_h)
    pad_x, pad_y = (girdi_w - yeni_w) / 2.0, (girdi_h - yeni_h) / 2.0
    sol, ust = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    tuval = np.full((girdi_h, girdi_w, 3), BOS_DEGER, dtype=np.uint8)
    tuval[ust:ust + yeni_h, sol:sol + yeni_w] = bgr
    if cv2 is not None and hasattr(cv2, "dnn"):
        x = cv2.dnn.blobFromImage(tuval, scalefactor=1.0 / 255.0, swapRB=True, crop=False)
    else:
        rgb = tuval[:, :, ::-1]
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
    return x, Letterbox(oran, float(sol), float(ust), h, w)


# --------------------------------------------------------------------------- çıktı çözümleme


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def coz(ciktilar: list[np.ndarray], lb: Letterbox, esik: float = 0.25, en_fazla: int = 300,
        nms_iou: float | None = None) -> np.ndarray:
    """Ham kafa çıktılarından [N,6] = (x1,y1,x2,y2,skor,sinif) üretir (orijinal piksel koordinatı).

    YOLO26 one2one kafası NMS gerektirmez; `nms_iou` verilirse ek (sınıf-bağımsız) NMS uygulanır.
    """
    kutular, skorlar, siniflar = [], [], []
    for i in range(len(ciktilar) // 2):
        kutu = np.asarray(ciktilar[2 * i], dtype=np.float32)[0]      # [4,H,W]
        sinif = np.asarray(ciktilar[2 * i + 1], dtype=np.float32)[0]  # [nc,H,W]
        nc, h, w = sinif.shape
        stride = STRIDES[i]
        olasilik = _sigmoid(sinif).reshape(nc, -1)                    # [nc, H*W]
        en_iyi = olasilik.max(axis=0)
        idx = np.flatnonzero(en_iyi >= esik)
        if idx.size == 0:
            continue
        ys, xs = np.divmod(idx, w)
        ax, ay = xs + 0.5, ys + 0.5
        k = kutu.reshape(4, -1)[:, idx]
        x1 = (ax - k[0]) * stride
        y1 = (ay - k[1]) * stride
        x2 = (ax + k[2]) * stride
        y2 = (ay + k[3]) * stride
        gecerli = (x2 > x1) & (y2 > y1)
        if not np.any(gecerli):
            continue
        kutular.append(np.stack([x1[gecerli], y1[gecerli], x2[gecerli], y2[gecerli]], axis=1))
        skorlar.append(en_iyi[idx[gecerli]])
        siniflar.append(olasilik[:, idx[gecerli]].argmax(axis=0))
    if not kutular:
        return np.zeros((0, 6), dtype=np.float32)
    kutu = np.concatenate(kutular)
    skor = np.concatenate(skorlar)
    sinif = np.concatenate(siniflar).astype(np.float32)
    if nms_iou is not None:
        tut = nms(kutu, skor, nms_iou)
        kutu, skor, sinif = kutu[tut], skor[tut], sinif[tut]
    sira = np.argsort(-skor)[:en_fazla]
    kutu, skor, sinif = kutu[sira], skor[sira], sinif[sira]
    # letterbox'tan orijinal görüntüye
    kutu[:, [0, 2]] = (kutu[:, [0, 2]] - lb.pad_x) / lb.oran
    kutu[:, [1, 3]] = (kutu[:, [1, 3]] - lb.pad_y) / lb.oran
    kutu[:, [0, 2]] = kutu[:, [0, 2]].clip(0, lb.orijinal_w)
    kutu[:, [1, 3]] = kutu[:, [1, 3]].clip(0, lb.orijinal_h)
    return np.concatenate([kutu, skor[:, None], sinif[:, None]], axis=1).astype(np.float32)


def iou_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a:[N,4], b:[M,4] (x1,y1,x2,y2) -> [N,M] IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    alan_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    alan_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return kesisim / np.maximum(alan_a[:, None] + alan_b[None, :] - kesisim, 1e-9)


def nms(kutu: np.ndarray, skor: np.ndarray, iou_esigi: float) -> np.ndarray:
    sira = np.argsort(-skor)
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        if sira.size == 1:
            break
        iou = iou_matrisi(kutu[i:i + 1], kutu[sira[1:]])[0]
        sira = sira[1:][iou <= iou_esigi]
    return np.asarray(tut, dtype=np.int64)


# --------------------------------------------------------------------------- ONNX Runtime


@dataclass
class ModelBilgisi:
    girdi_ad: str
    girdi_h: int
    girdi_w: int
    saglayici: str          # "TIDL" ya da "CPU"
    aciklama: str


def _model_dizini() -> Path:
    return Path(__file__).resolve().parent.parent / "model"


def varsayilan_model() -> Path:
    adaylar = sorted(_model_dizini().glob("*.onnx"))
    if not adaylar:
        raise FileNotFoundError("model/ altında .onnx dosyası yok (kurulum adımlarına bakın)")
    return adaylar[0]


def artifacts_dizini(model_yolu: Path) -> Path | None:
    """TIDL derleme çıktıları: model/artifacts/ (içinde *_tidl_net.bin vb. dosyalar)."""
    d = model_yolu.parent / "artifacts"
    return d if d.is_dir() and any(d.iterdir()) else None


class Tespitci:
    """ONNX Runtime oturumu. `arka_uc`: auto | tidl | cpu (ya da FALCON_ARKA_UC ortam değişkeni)."""

    def __init__(self, model_yolu: str | Path | None = None, arka_uc: str | None = None,
                 cpu_is_parcacigi: int | None = None):
        import onnxruntime as ort

        self.model_yolu = Path(model_yolu) if model_yolu else varsayilan_model()
        arka_uc = (arka_uc or os.environ.get("FALCON_ARKA_UC", "auto")).lower()
        mevcut = ort.get_available_providers()
        art = artifacts_dizini(self.model_yolu)

        so = ort.SessionOptions()
        if cpu_is_parcacigi:
            so.intra_op_num_threads = cpu_is_parcacigi

        kullan_tidl = arka_uc in ("auto", "tidl") and "TIDLExecutionProvider" in mevcut and art is not None
        if arka_uc == "tidl" and not kullan_tidl:
            raise RuntimeError(
                "TIDL istendi ama kullanılamıyor: "
                f"TIDLExecutionProvider mevcut={'TIDLExecutionProvider' in mevcut}, artifacts={art}. "
                "`sudo su; source /opt/t3-edgeai-env` ile ortamı yükleyin.")
        if kullan_tidl:
            tidl_opts = {
                "artifacts_folder": str(art),
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
            }
            self.oturum = ort.InferenceSession(
                str(self.model_yolu), sess_options=so,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_opts, {}])
            aktif = self.oturum.get_providers()
            if "TIDLExecutionProvider" in aktif:
                saglayici, aciklama = "TIDL", f"TIDLExecutionProvider, artifacts={art}"
            elif arka_uc == "tidl":
                raise RuntimeError(f"TIDLExecutionProvider etkinleşmedi (aktif sağlayıcılar: {aktif})")
            else:
                saglayici, aciklama = "CPU", f"CPUExecutionProvider (TIDL başlatılamadı; aktif={aktif})"
        else:
            self.oturum = ort.InferenceSession(str(self.model_yolu), sess_options=so,
                                               providers=["CPUExecutionProvider"])
            neden = "istendi" if arka_uc == "cpu" else (
                "TIDLExecutionProvider yok" if "TIDLExecutionProvider" not in mevcut else "artifacts yok")
            saglayici, aciklama = "CPU", f"CPUExecutionProvider ({neden})"

        girdi = self.oturum.get_inputs()[0]
        _, _, h, w = girdi.shape
        self.bilgi = ModelBilgisi(girdi.name, int(h), int(w), saglayici, aciklama)
        self.cikti_adlari = [o.name for o in self.oturum.get_outputs()]

    def ham(self, x: np.ndarray) -> list[np.ndarray]:
        return self.oturum.run(self.cikti_adlari, {self.bilgi.girdi_ad: x})

    def tespit_et(self, bgr: np.ndarray, esik: float = 0.25, en_fazla: int = 300,
                  nms_iou: float | None = None) -> np.ndarray:
        x, lb = on_isle(bgr, self.bilgi.girdi_h, self.bilgi.girdi_w)
        return coz(self.ham(x), lb, esik, en_fazla, nms_iou)

    def isit(self, adet: int = 3) -> None:
        x = np.zeros((1, 3, self.bilgi.girdi_h, self.bilgi.girdi_w), dtype=np.float32)
        for _ in range(adet):
            self.ham(x)
