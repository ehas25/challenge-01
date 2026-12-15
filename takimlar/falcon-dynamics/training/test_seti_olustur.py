"""Eğitim verisinin `test` bölümünden test-seti/ klasörünü üretir (yarışma biçimi: Test Seti Biçimleri).

- Kaynak videolara göre orantılı, sabit tohumla örnekler; boş etiketli (nesnesiz) kareler de girer.
- Yüz algılayıcı (OpenCV YuNet) ile yüz içerebilecek kareleri eler (şartname md. 8: kişisel veri).
  Bu otomatik denetim yeterli DEĞİLDİR; üretilen setin gözle gözden geçirilmesi gerekir
  (training/test_seti_onizleme.py ile kontak sayfası üretilir).
- Dosyalar ornek_0001.jpg / ornek_0001.txt biçiminde adlandırılır; kaynak eşlemesi docs/ altına yazılır.

    python training/test_seti_olustur.py --veri <.../talon_uav_project_final> --adet 300
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

KAYNAK = re.compile(r"(.+?)_frame_\d+_")


def yuz_var_mi(bgr, algilayici) -> bool:
    """YuNet (OpenCV Zoo, MIT) ile yüz var mı bakar; model yoksa denetim atlanır."""
    if algilayici is None:
        return False
    h, w = bgr.shape[:2]
    if min(h, w) < 480:  # küçük karelerde yüzleri yakalamak için büyüt
        oran = 480 / min(h, w)
        bgr = cv2.resize(bgr, None, fx=oran, fy=oran)
        h, w = bgr.shape[:2]
    algilayici.setInputSize((w, h))
    _, yuzler = algilayici.detect(bgr)
    return yuzler is not None and len(yuzler) > 0

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, type=Path, help="data.yaml'ın bulunduğu klasör")
    p.add_argument("--bolum", default="test")
    p.add_argument("--adet", type=int, default=300)
    p.add_argument("--tohum", type=int, default=26)
    p.add_argument("--yuz-modeli", type=Path, default=None, help="YuNet ONNX (face_detection_yunet_2023mar.onnx)")
    p.add_argument("--yuz-esik", type=float, default=0.3, help="YuNet güven eşiği (düşük = daha sıkı eleme)")
    p.add_argument("--hedef", type=Path, default=Path("test-seti"))
    p.add_argument("--eslem", type=Path, default=Path("docs/test_seti_kaynak.csv"))
    args = p.parse_args()

    resimler = sorted((args.veri / args.bolum / "images").glob("*.jpg"))
    gruplar = defaultdict(list)
    for r in resimler:
        m = KAYNAK.match(r.name)
        gruplar[m.group(1) if m else "diger"].append(r)

    rng = random.Random(args.tohum)
    algilayici = None
    if args.yuz_modeli and args.yuz_modeli.is_file():
        algilayici = cv2.FaceDetectorYN.create(str(args.yuz_modeli), "", (320, 320), args.yuz_esik)
    else:
        print("UYARI: yüz modeli yok; otomatik yüz denetimi atlandı (görsel denetim şart)")
    secilen, elenen = [], 0
    toplam = len(resimler)
    for kaynak, liste in sorted(gruplar.items()):
        hedef_adet = max(1, round(args.adet * len(liste) / toplam))
        rng.shuffle(liste)
        alinan = 0
        for r in liste:
            if alinan >= hedef_adet:
                break
            if yuz_var_mi(cv2.imread(str(r)), algilayici):
                elenen += 1
                continue
            secilen.append((kaynak, r))
            alinan += 1

    rng.shuffle(secilen)
    secilen = secilen[:args.adet]
    if args.hedef.exists():
        for yol in ("goruntuler", "etiketler"):
            shutil.rmtree(args.hedef / yol, ignore_errors=True)
    (args.hedef / "goruntuler").mkdir(parents=True, exist_ok=True)
    (args.hedef / "etiketler").mkdir(parents=True, exist_ok=True)
    (args.hedef / "siniflar.txt").write_text("talon_uav\n", encoding="utf-8")
    args.eslem.parent.mkdir(parents=True, exist_ok=True)
    bos = 0
    with open(args.eslem, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ornek", "kaynak_video", "kaynak_dosya"])
        for i, (kaynak, r) in enumerate(sorted(secilen, key=lambda s: s[1].name), 1):
            ad = f"ornek_{i:04d}"
            shutil.copyfile(r, args.hedef / "goruntuler" / f"{ad}.jpg")
            etiket = args.veri / args.bolum / "labels" / (r.stem + ".txt")
            metin = etiket.read_text(encoding="utf-8") if etiket.is_file() else ""
            bos += int(not metin.strip())
            (args.hedef / "etiketler" / f"{ad}.txt").write_text(metin, encoding="utf-8")
            w.writerow([ad, kaynak, r.name])
    print(f"{len(secilen)} örnek yazıldı ({bos} nesnesiz); yüz şüphesiyle elenen: {elenen}")


if __name__ == "__main__":
    main()
