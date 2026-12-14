"""YOLO26s ince ayar (fine-tuning) betiği: COCO ön eğitimli yolo26s.pt -> talon_uav tek sınıflı dedektör.

Teslim edilen `best.pt` ağırlığı Kaggle GPU üzerinde bu ayarlarla (1280 px, batch 8, 100 epoch hedefi,
varsayılan Ultralytics artırmaları: mosaic=1.0, scale=0.5, fliplr=0.5) eğitilmiştir. Betik, aynı
eğitimi yeniden üretmek için orijinal çalıştırmanın temiz bir kopyasıdır.

    python training/egitim.py --veri <.../data.yaml> --cihaz 0

data.yaml biçimi (YOLO): train/val/test klasörleri + `nc: 1`, `names: ['talon_uav']`.
Eğitim verisi paylaşılmamıştır (README "Model" bölümüne bakın).
"""

from __future__ import annotations

import argparse


def main() -> None:
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, help="data.yaml yolu")
    p.add_argument("--agirlik", default="yolo26s.pt", help="ön eğitimli başlangıç ağırlığı")
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1280, help="küçük/uzak hedefler için 1280")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cihaz", default="0")
    p.add_argument("--proje", default="runs")
    p.add_argument("--ad", default="talon_tracker")
    args = p.parse_args()

    model = YOLO(args.agirlik)
    sonuc = model.train(data=args.veri, epochs=args.epoch, imgsz=args.imgsz, batch=args.batch,
                        device=args.cihaz, project=args.proje, name=args.ad, seed=0)
    print("en iyi ağırlık:", sonuc.save_dir, "/weights/best.pt")


if __name__ == "__main__":
    main()
