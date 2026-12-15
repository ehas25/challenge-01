"""TIDL kalibrasyonu için EĞİTİM bölümünden görüntü örnekler (hedefli + hedefsiz karışık).

Kalibrasyon görüntüleri repoya KONMAZ (yalnızca derleme makinesinde gerekir).

    python training/kalibrasyon_olustur.py --veri <.../talon_uav_project_final> --hedef kalibrasyon --adet 64
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, type=Path)
    p.add_argument("--hedef", type=Path, default=Path("kalibrasyon"))
    p.add_argument("--adet", type=int, default=64)
    p.add_argument("--tohum", type=int, default=7)
    args = p.parse_args()

    resimler = sorted((args.veri / "train" / "images").glob("*.jpg"))
    rng = random.Random(args.tohum)
    rng.shuffle(resimler)
    hedef_poz = args.adet * 3 // 4
    hedef_neg = args.adet - hedef_poz
    pozitif, negatif = [], []
    for r in resimler:
        if len(pozitif) >= hedef_poz and len(negatif) >= hedef_neg:
            break
        etiket = args.veri / "train" / "labels" / (r.stem + ".txt")
        dolu = etiket.is_file() and etiket.read_text(encoding="utf-8").strip()
        if dolu and len(pozitif) < hedef_poz:
            pozitif.append(r)
        elif not dolu and len(negatif) < hedef_neg:
            negatif.append(r)
    secim = pozitif + negatif
    args.hedef.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(secim):
        shutil.copyfile(r, args.hedef / f"kal_{i:03d}.jpg")
    print(f"{len(secim)} kalibrasyon görüntüsü -> {args.hedef}")


if __name__ == "__main__":
    main()
