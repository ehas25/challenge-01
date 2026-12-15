"""YOLO26 (Ultralytics) ağırlığını hızlandırıcı dostu ONNX'e aktarır.

Standart `model.export(format="onnx")` kutu çözümleme, sigmoid ve top-k düğümlerini grafiğe koyar;
bu düğümler TIDL'de CPU'ya düşer ve 8 bit niceleme doğruluğunu bozar. Bu betik grafiği kafanın
ham evrişim çıktılarında keser (bkz. src/tespit.py): 6 çıktı = (kutu, sinif) x stride 8/16/32.
NMS gerektirmeyen YOLO26 "one2one" kafası kullanılır.

Kullanım:
    python training/onnx_aktar.py --agirlik best.pt --cikti model/falcon_yolo26s_480x640.onnx --yukseklik 480 --genislik 640
"""

from __future__ import annotations

import argparse
import types
from pathlib import Path

import torch


def ham_forward(self, x):
    """Detect.forward yerine: her ölçek için (kutu, sinif) ham evrişim çıktıları."""
    box = self.one2one_cv2 if hasattr(self, "one2one_cv2") else self.cv2
    cls = self.one2one_cv3 if hasattr(self, "one2one_cv3") else self.cv3
    cikti = []
    for i in range(self.nl):
        cikti.append(box[i](x[i]))
        cikti.append(cls[i](x[i]))
    return tuple(cikti)


def sppf_3x3_donustur(model: torch.nn.Module) -> int:
    """SPPF içindeki 5x5 stride-1 MaxPool'u matematiksel olarak eşdeğer iki 3x3 stride-1 MaxPool'a böler.

    TIDL (AM67A), 5x5 stride-1 MaxPool'u desteklemediği için ağı CPU'ya bölüyordu; iki ardışık
    3x3 stride-1 (pad=1) MaxPool bit-düzeyinde aynı çıktıyı üretir ve tüm ağı tek hızlandırıcı
    alt grafiğinde tutar.
    """
    degisen = 0
    for modul in model.modules():
        if hasattr(modul, "m") and isinstance(modul.m, torch.nn.MaxPool2d):
            if modul.m.kernel_size in (5, (5, 5)) and modul.m.stride in (1, (1, 1)) and modul.m.padding in (2, (2, 2)):
                modul.m = torch.nn.Sequential(
                    torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                    torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                )
                degisen += 1
    return degisen


def main() -> None:
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--agirlik", required=True, type=Path)
    p.add_argument("--cikti", required=True, type=Path)
    p.add_argument("--yukseklik", type=int, default=480)
    p.add_argument("--genislik", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--sadelestirme-yok", action="store_true", help="onnxslim sadeleştirmesini atla")
    p.add_argument("--sppf-5x5", action="store_true", help="SPPF 5x5 MaxPool'u 2x(3x3) olarak bölme")
    args = p.parse_args()

    yolo = YOLO(str(args.agirlik))
    model = yolo.model.float().eval()
    model.fuse(verbose=False)  # Conv+BN birleştir
    if not args.sppf_5x5:
        n = sppf_3x3_donustur(model)
        if n:
            print(f"SPPF 5x5 MaxPool -> 2x(3x3) dönüştürüldü ({n} blok)")
    kafa = model.model[-1]
    assert kafa.reg_max == 1, "bu betik YOLO26 (reg_max=1) içindir"
    assert hasattr(kafa, "one2one_cv2"), "one2one kafası yok: model YOLO26 uçtan uca değil"
    kafa.forward = types.MethodType(ham_forward, kafa)

    ornek = torch.zeros(1, 3, args.yukseklik, args.genislik)
    ad = []
    for i, s in enumerate((8, 16, 32)):
        ad += [f"kutu{i}", f"sinif{i}"]
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, ornek, str(args.cikti), opset_version=args.opset, input_names=["goruntu"],
                          output_names=ad, dynamo=False)
    if not args.sadelestirme_yok:
        # Shape/Gather/Div gibi statik şekil düğümlerini sabitlere katlar (TIDL için gerekli)
        import onnx
        import onnxslim
        onnxslim.slim(str(args.cikti), output_model=str(args.cikti))
        m = onnx.load(str(args.cikti))
        if m.ir_version > 8:  # karttaki onnxruntime 1.15 uyumu
            m.ir_version = 8
            onnx.save(m, str(args.cikti))
    print(f"yazıldı: {args.cikti} ({args.cikti.stat().st_size / 1e6:.1f} MB), girdi 1x3x{args.yukseklik}x{args.genislik}")
    print("sınıflar:", yolo.names)


if __name__ == "__main__":
    main()
