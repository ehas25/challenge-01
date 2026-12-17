"""YOLO26s ince ayar (fine-tuning) betiği: COCO ön eğitimli yolo26s.pt -> talon_uav tek sınıflı dedektör.

İki aşamalı eğitim:
1) Temel eğitim: `yolo26s.pt` başlangıçlı, 1280 px, batch 8, Kaggle GPU üzerinde 31 epoch (SiLU).
2) Hızlandırıcı (AM67A C7x/TIDL) uyumlu ince ayar: T3-GEM-O1 SDK 11.0 üzerinde SiLU + 3x3 stride-1
   evrişim birleşimi C7x donanım kilitlenmesine yol açtığı için tüm `nn.SiLU` aktivasyonları
   `nn.Hardswish` ile değiştirilip (`--hardswish`), 640 px çözünürlükte 6 epoch ince ayar yapılmıştır.

    python training/egitim.py --veri <.../data.yaml> --agirlik best.pt --epoch 6 --imgsz 640 --batch 16 --hardswish

data.yaml biçimi (YOLO): train/val/test klasörleri + `nc: 1`, `names: ['talon_uav']`.
Eğitim verisi paylaşılmamıştır (README "Model" bölümüne bakın).
"""

from __future__ import annotations

import argparse

import torch.nn as nn


def silu_to_hardswish(modul: nn.Module) -> int:
    """Modeldeki tüm nn.SiLU katmanlarını T3-GEM-O1 TIDL uyumlu nn.Hardswish ile değiştirir."""
    degisen = 0
    for ad, alt in list(modul.named_children()):
        if isinstance(alt, nn.SiLU):
            setattr(modul, ad, nn.Hardswish(inplace=True))
            degisen += 1
        else:
            degisen += silu_to_hardswish(alt)
    return degisen


def main() -> None:
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class HardswishEgitici(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            m = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            n = silu_to_hardswish(m)
            if n:
                print(f"SiLU -> nn.Hardswish dönüştürüldü ({n} katman)")
            return m

        def setup_model(self):
            ckpt = super().setup_model()
            n = silu_to_hardswish(self.model)
            if n:
                print(f"SiLU -> nn.Hardswish dönüştürüldü ({n} katman)")
            return ckpt

    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, help="data.yaml yolu")
    p.add_argument("--agirlik", default="yolo26s.pt", help="ön eğitimli başlangıç ağırlığı")
    p.add_argument("--epoch", type=int, default=6)
    p.add_argument("--imgsz", type=int, default=640, help="dağıtım çözünürlüğü (640)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--cihaz", default="0")
    p.add_argument("--proje", default="runs")
    p.add_argument("--ad", default="talon_tracker_hardswish")
    p.add_argument("--hardswish", action="store_true", default=True,
                   help="T3-GEM-O1 TIDL uyumu için nn.SiLU -> nn.Hardswish kullan")
    p.add_argument("--orijinal-silu", action="store_true", help="SiLU aktivasyonunu koru")
    args = p.parse_args()

    model = YOLO(args.agirlik)
    ek = {"trainer": HardswishEgitici, "lr0": 0.001, "lrf": 0.05, "warmup_epochs": 1, "close_mosaic": 2}
    if args.orijinal_silu:
        ek = {}
    sonuc = model.train(data=args.veri, epochs=args.epoch, imgsz=args.imgsz, batch=args.batch,
                        device=args.cihaz, project=args.proje, name=args.ad, seed=0, **ek)
    print("en iyi ağırlık:", sonuc.save_dir, "/weights/best.pt")


if __name__ == "__main__":
    main()
