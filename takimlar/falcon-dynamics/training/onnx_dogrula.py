"""Dışa aktarılan ONNX'i denetler ve Ultralytics çıktısıyla karşılaştırır.

    python training/onnx_dogrula.py --agirlik best.pt --model model/falcon_yolo26s_480x640.onnx --goruntuler test-seti/goruntuler
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tespit import Tespitci, goruntu_oku, iou_matrisi  # noqa: E402


def main() -> None:
    import onnx
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--agirlik", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--goruntuler", required=True, type=Path)
    p.add_argument("--adet", type=int, default=40)
    args = p.parse_args()

    m = onnx.load(str(args.model))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print("opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
    print("op türleri:", dict(ops))
    for o in m.graph.output:
        print("çıktı", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])

    tespitci = Tespitci(args.model, "cpu")
    yolo = YOLO(str(args.agirlik))
    yolukl = sorted(y for y in args.goruntuler.iterdir() if y.suffix.lower() in (".jpg", ".png"))[:args.adet]
    uyum = fark = toplam = 0
    for yol in yolukl:
        img = goruntu_oku(yol)
        bizim = tespitci.tespit_et(img, esik=0.25)
        r = yolo.predict(img, imgsz=(tespitci.bilgi.girdi_h, tespitci.bilgi.girdi_w),
                         conf=0.25, verbose=False, device="cpu")[0].boxes
        ref = np.concatenate([r.xyxy.cpu().numpy(), r.conf.cpu().numpy()[:, None]], axis=1) if len(r) else np.zeros((0, 5))
        toplam += 1
        if len(bizim) == len(ref) == 0:
            uyum += 1
            continue
        iou = iou_matrisi(bizim[:, :4], ref[:, :4])
        ok = len(bizim) == len(ref) and (iou.max(axis=1) > 0.9).all()
        uyum += int(ok)
        if not ok:
            fark += 1
            print(f"FARK {yol.name}: bizim={len(bizim)} ultralytics={len(ref)}",
                  bizim[:2, 4].round(3).tolist(), ref[:2, 4].round(3).tolist() if len(ref) else [])
    print(f"uyum {uyum}/{toplam}")


if __name__ == "__main__":
    main()
