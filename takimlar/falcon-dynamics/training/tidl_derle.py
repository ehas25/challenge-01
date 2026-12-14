#!/usr/bin/env python3
"""ONNX modelini T3-GEM-O1 hızlandırıcısı (TI C7x/MMA, TIDL) için derler.

Derleme x86 Linux ana bilgisayarda yapılır (kartta değil). Kartın Edge AI sürümü (SDK 11.0) ile uyumlu
`edgeai-tidl-tools` etiketi kullanılmalıdır; T3 forumundaki yönlendirmeye göre `11_00_06_00`.
Ortam hazırlığı için training/DERLEME.md dosyasına bakın. Özet:

    export SOC=am67a
    cd edgeai-tidl-tools && source ./tidl_tools_setup.sh   # TIDL_TOOLS_PATH ve LD_LIBRARY_PATH ayarlar
    python3 training/tidl_derle.py --model model/falcon_yolo26s_480x640.onnx \
        --kalibrasyon <kalibrasyon_goruntuleri/> --cikti model/artifacts

Kalibrasyon görüntüleri EĞİTİM verisinden seçilir (test-seti/ DEĞİL). 8 bit niceleme için 50-100 görüntü
yeterlidir; hedefi içeren ve içermeyen karelerin karışımı önerilir.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from tespit import goruntu_oku, on_isle  # noqa: E402


def main() -> int:
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--kalibrasyon", required=True, type=Path, help="kalibrasyon görüntüleri klasörü")
    p.add_argument("--cikti", required=True, type=Path, help="artifacts klasörü (varsa silinir)")
    p.add_argument("--adet", type=int, default=64, help="kalibrasyon kare sayısı")
    p.add_argument("--iterasyon", type=int, default=20, help="kalibrasyon iterasyonu")
    p.add_argument("--bit", type=int, choices=[8, 16], default=8)
    p.add_argument("--dogruluk", type=int, choices=[0, 1, 9], default=1,
                   help="accuracy_level: 0 hızlı, 1 dengeli (önerilen), 9 gelişmiş kalibrasyon")
    p.add_argument("--cikti-16bit", default="",
                   help="16 bit tutulacak katman çıktı adları (virgülle); örn. kafa çıktıları için "
                        "'kutu0,sinif0,kutu1,sinif1,kutu2,sinif2'")
    p.add_argument("--tidl-tools", default=os.environ.get("TIDL_TOOLS_PATH"))
    p.add_argument("--hata-ayikla", type=int, default=0)
    args = p.parse_args()

    if not args.tidl_tools or not Path(args.tidl_tools).is_dir():
        print("HATA: TIDL_TOOLS_PATH ayarlı değil (edgeai-tidl-tools: source ./tidl_tools_setup.sh)", file=sys.stderr)
        return 2
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        print("HATA: TIDLCompilationProvider yok; TI'nin onnxruntime paketi (edgeai-tidl-tools) kullanılmalı.",
              file=sys.stderr)
        return 2

    resimler = sorted(y for y in args.kalibrasyon.iterdir() if y.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(resimler) < 8:
        print("HATA: kalibrasyon klasöründe yeterli görüntü yok", file=sys.stderr)
        return 2
    resimler = resimler[:: max(1, len(resimler) // args.adet)][: args.adet]

    shutil.rmtree(args.cikti, ignore_errors=True)
    args.cikti.mkdir(parents=True)

    secenekler = {
        "tidl_tools_path": args.tidl_tools,
        "artifacts_folder": str(args.cikti.resolve()),
        "tensor_bits": args.bit,
        "accuracy_level": args.dogruluk,
        "debug_level": args.hata_ayikla,
        "advanced_options:calibration_frames": len(resimler),
        "advanced_options:calibration_iterations": args.iterasyon,
    }
    if args.cikti_16bit:
        secenekler["advanced_options:output_feature_16bit_names_list"] = args.cikti_16bit

    oturum = ort.InferenceSession(
        str(args.model), sess_options=ort.SessionOptions(),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}])
    girdi = oturum.get_inputs()[0]
    _, _, h, w = girdi.shape
    print(f"derleme başladı: {args.model.name} girdi {w}x{h}, {len(resimler)} kalibrasyon karesi, {args.bit} bit")
    for i, yol in enumerate(resimler, 1):
        x, _ = on_isle(goruntu_oku(yol), h, w)
        oturum.run(None, {girdi.name: x.astype(np.float32)})
        print(f"  kalibrasyon {i}/{len(resimler)}", end="\r", flush=True)
    print("\nbitti. Çıktılar:", args.cikti)
    for f in sorted(args.cikti.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / 1e6:.2f} MB)" if f.is_file() else f"  {f.name}/")
    print("\nSonraki adım: tar -czf model/tidl_artifacts.tar.gz -C model artifacts ; sha256sum model/tidl_artifacts.tar.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
