"""Nesne tespiti başarım metrikleri (saf numpy): mAP@0.5, mAP@0.5:0.95, kesinlik, duyarlılık.

AP, COCO tarzı 101 noktalı enterpolasyonla hesaplanır. Eşleştirme: skora göre azalan sırada,
her tahmin aynı görüntüdeki, aynı sınıftan, henüz eşleşmemiş en yüksek IoU'lu etiketle eşleşir.
"""

from __future__ import annotations

import numpy as np

from tespit import iou_matrisi

IOU_ESIKLERI = np.round(np.linspace(0.5, 0.95, 10), 2)


def _ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO tarzı 101 noktalı AP: her r eşiği için, recall >= r olan en yüksek kesinlik (yoksa 0)."""
    if len(recall) == 0:
        return 0.0
    zarf = np.flip(np.maximum.accumulate(np.flip(precision)))  # kesinlik zarfı
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, x, side="left")
    q = np.zeros(101)
    gecerli = idx < len(recall)
    q[gecerli] = zarf[idx[gecerli]]
    return float(q.mean())


def degerlendir(tahminler: list[np.ndarray], etiketler: list[np.ndarray], sinif_sayisi: int,
                islem_esigi: float = 0.25) -> dict:
    """tahminler[i]: [N,6] (x1,y1,x2,y2,skor,sinif); etiketler[i]: [M,5] (sinif,x1,y1,x2,y2).

    Döndürür: mAP50, mAP50_95, precision, recall (islem_esigi skorundan sonrası, IoU=0.5).
    """
    ap_tablosu = np.zeros((sinif_sayisi, len(IOU_ESIKLERI)))
    tp_islem = fp_islem = fn_islem = 0
    sinif_var = np.zeros(sinif_sayisi, dtype=bool)

    for c in range(sinif_sayisi):
        toplam_etiket = sum(int((e[:, 0] == c).sum()) for e in etiketler if len(e))
        if toplam_etiket == 0:
            continue
        sinif_var[c] = True
        kayitlar = []  # (skor, goruntu_no)
        for gi, t in enumerate(tahminler):
            for j in np.flatnonzero(t[:, 5] == c) if len(t) else []:
                kayitlar.append((float(t[j, 4]), gi, int(j)))
        kayitlar.sort(key=lambda k: -k[0])

        for ti, esik in enumerate(IOU_ESIKLERI):
            eslesti = {gi: np.zeros(int((e[:, 0] == c).sum()), dtype=bool) for gi, e in enumerate(etiketler)}
            tp = np.zeros(len(kayitlar))
            for k, (skor, gi, j) in enumerate(kayitlar):
                gt = etiketler[gi][etiketler[gi][:, 0] == c][:, 1:5] if len(etiketler[gi]) else np.zeros((0, 4))
                if len(gt) == 0:
                    continue
                iou = iou_matrisi(tahminler[gi][j:j + 1, :4], gt)[0]
                iou = np.where(eslesti[gi], -1.0, iou)
                en = int(iou.argmax())
                if iou[en] >= esik:
                    tp[k] = 1
                    eslesti[gi][en] = True
            tpc = np.cumsum(tp)
            fpc = np.cumsum(1 - tp)
            recall = tpc / toplam_etiket
            precision = tpc / np.maximum(tpc + fpc, 1e-9)
            ap_tablosu[c, ti] = _ap(recall, precision) if len(kayitlar) else 0.0

            if esik == 0.5:  # işlem noktasında kesinlik/duyarlılık
                secili = np.array([k[0] >= islem_esigi for k in kayitlar], dtype=bool)
                tp_islem += int((tp[secili] == 1).sum()) if len(tp) else 0
                fp_islem += int((tp[secili] == 0).sum()) if len(tp) else 0
                fn_islem += toplam_etiket - (int((tp[secili] == 1).sum()) if len(tp) else 0)

    # etiketi olmayan görüntülerdeki yanlış alarmlar da kesinliğe girsin diye FP zaten sayıldı
    var = sinif_var
    return {
        "mAP50": float(ap_tablosu[var, 0].mean()) if var.any() else 0.0,
        "mAP50_95": float(ap_tablosu[var].mean()) if var.any() else 0.0,
        "precision": tp_islem / max(tp_islem + fp_islem, 1),
        "recall": tp_islem / max(tp_islem + fn_islem, 1),
    }

