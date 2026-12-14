#!/usr/bin/env python3
"""test-seti/ üzerinde modeli çalıştırır, mAP hesaplar ve sonuc.json yazar.

Kullanım (degerlendir.sh bunu çağırır):
    python3 src/degerlendir.py --test-seti test-seti --sonuc $CIKTI_DIZINI/sonuc.json

Test seti biçimi (nesne tespiti):
    test-seti/siniflar.txt, test-seti/goruntuler/*.jpg|png, test-seti/etiketler/*.txt (YOLO biçimi)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrik import degerlendir  # noqa: E402
from tespit import Tespitci, goruntu_oku, on_isle, coz  # noqa: E402


def etiket_oku(yol: Path, w: int, h: int) -> np.ndarray:
    """YOLO etiketini [M,5] = (sinif,x1,y1,x2,y2) piksel koordinatına çevirir."""
    if not yol.is_file():
        return np.zeros((0, 5), dtype=np.float32)
    satirlar = [s.split() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not satirlar:
        return np.zeros((0, 5), dtype=np.float32)
    a = np.asarray([[float(v) for v in s[:5]] for s in satirlar], dtype=np.float32)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([a[:, 0], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    p.add_argument("--sonuc", type=Path, default=Path("sonuc.json"))
    p.add_argument("--model", type=Path, default=None, help="varsayılan: model/*.onnx")
    p.add_argument("--arka-uc", choices=["auto", "tidl", "cpu"], default=None,
                   help="auto: TIDL varsa hızlandırıcı, yoksa CPU")
    p.add_argument("--islem-esigi", type=float, default=0.25, help="kesinlik/duyarlılık için skor eşiği")
    p.add_argument("--en-fazla", type=int, default=0, help="yalnızca ilk N görüntü (0: hepsi; hata ayıklama)")
    args = p.parse_args()

    siniflar = [s.strip() for s in (args.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    goruntuler = sorted(
        y for y in (args.test_seti / "goruntuler").iterdir() if y.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.en_fazla:
        goruntuler = goruntuler[:args.en_fazla]
    if not goruntuler:
        print("HATA: test-seti/goruntuler/ boş", file=sys.stderr)
        return 2

    tespitci = Tespitci(args.model, args.arka_uc)
    b = tespitci.bilgi
    print(f"model={tespitci.model_yolu.name} girdi={b.girdi_w}x{b.girdi_h} saglayici={b.saglayici} ({b.aciklama})", flush=True)
    tespitci.isit(5)

    tahminler, etiketler, toplam_ms, adimlar_ms = [], [], [], []
    for i, yol in enumerate(goruntuler):
        img = goruntu_oku(yol)
        h, w = img.shape[:2]
        etiketler.append(etiket_oku(args.test_seti / "etiketler" / (yol.stem + ".txt"), w, h))

        t0 = time.perf_counter()
        x, lb = on_isle(img, b.girdi_h, b.girdi_w)
        t1 = time.perf_counter()
        ham = tespitci.ham(x)
        t2 = time.perf_counter()
        tahminler.append(coz(ham, lb, esik=0.001, en_fazla=300))  # mAP için düşük eşik
        t3 = time.perf_counter()
        toplam_ms.append((t3 - t0) * 1000)
        adimlar_ms.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000))
        if (i + 1) % 50 == 0 or i + 1 == len(goruntuler):
            print(f"{i + 1}/{len(goruntuler)} ort={np.mean(toplam_ms):.1f} ms", flush=True)

    m = degerlendir(tahminler, etiketler, len(siniflar), args.islem_esigi)
    toplam = np.asarray(toplam_ms)
    adim = np.asarray(adimlar_ms).mean(axis=0)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(m["mAP50"], 4),
        "fps": round(1000.0 / float(toplam.mean()), 2),
        "gecikme_ort_ms": round(float(toplam.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(toplam, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(m["mAP50_95"], 4),
            "precision@0.25": round(m["precision"], 4),
            "recall@0.25": round(m["recall"], 4),
            "on_isleme_ms": round(float(adim[0]), 2),
            "model_ms": round(float(adim[1]), 2),
            "cozumleme_ms": round(float(adim[2]), 2),
        },
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.sonuc.parent / "calisma_bilgisi.json").write_text(
        json.dumps({"model": tespitci.model_yolu.name, "girdi": [b.girdi_w, b.girdi_h],
                    "saglayici": b.saglayici, "aciklama": b.aciklama}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
