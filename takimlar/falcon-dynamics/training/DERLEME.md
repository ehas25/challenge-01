# Hızlandırıcı (TIDL) derleme kılavuzu

Modelin evrişim katmanlarını T3-GEM-O1'in C7x/MMA hızlandırıcısına yerleştirmek için ONNX modeli **x86 Linux**
bir bilgisayarda TI `edgeai-tidl-tools` ile derlenir. Derleme çıktısı (`artifacts/`) karta taşınır ve çalışma
zamanında `TIDLExecutionProvider` tarafından okunur. Windows'ta WSL2 (Ubuntu 22.04) yeterlidir.

> **Sürüm uyumu:** Karttaki `t3-gem-o1-edgeai 11.0` ile derleme araçları aynı SDK ailesinden olmalıdır. T3 forumunda
> `11_00_06_00` etiketi önerilmiştir; kartta `source /opt/t3-edgeai-env` çıktısındaki SDK sürümünü kontrol edin.

## 1. Araçları kur (bir kez)

```bash
git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git
cd edgeai-tidl-tools
git checkout 11_00_06_00
export SOC=am67a
source ./setup.sh                  # TI araçlarını ve onnxruntime-tidl paketini indirir/kurar (Python 3.10)
source ./setup_env.sh am67a        # TIDL_TOOLS_PATH, LD_LIBRARY_PATH
```

## 2. Kalibrasyon görüntülerini hazırla (eğitim verisinden)

```bash
python3 training/kalibrasyon_olustur.py --veri <talon_uav_project_final> --hedef kalibrasyon --adet 64
```

## 3. Derle

`training/onnx_aktar.py`, T3-GEM-O1 (AM67A SDK 11.0 / C7x bellenimi `11_00_00_00`) üzerinde sorunsuz ve tek alt grafikte çalışması için iki grafik dönüşümü uygular:
1. SPPF bloğundaki üç `5×5 stride=1 MaxPool` katmanı matematiksel olarak bit-düzeyinde eşdeğer (`max diff = 0.0`) ikişer `3×3 stride=1 MaxPool`'a bölünür.
2. Tüm `nn.Hardswish` aktivasyonları matematiksel olarak birebir eşdeğer `x * clip(x / 6 + 0.5, 0, 1)` (`Mul+Add+Clip+Mul`) biçimine açılır. Donanım testlerinde AM67A SDK 11.0 C7x çekirdeğinin hem `Sigmoid` tabanlı `SiLU` hem de kaynaşık ONNX `HardSwish` düğümleriyle tam ağda kilitlendiği; `Clip+Mul` açılımının ise kilitlenmeyi tamamen ortadan kaldırdığı doğrulanmıştır.

Böylece tüm **534 ONNX düğümü** tek bir C7x/MMA alt grafiğinde hızlandırıcıya gider (CPU'da 0 düğüm).

```bash
python3 training/tidl_derle.py \
    --model model/falcon_yolo26s_384x512.onnx \
    --kalibrasyon kalibrasyon \
    --cikti model/artifacts \
    --adet 16 --iterasyon 1 --bit 8 --dogruluk 0
```

> **Donanım notu:** AM67A SDK 11.0 üzerinde karma 8/16 bit çıktı seçeneği (`--cikti-16bit`) C7x çekirdeğinde kilitlenmeye yol açtığı için saf 8 bit (`--bit 8`) derleme kullanılmıştır; bu ayar 512×384 girişle 300 test karesinde `mAP@0.5 = 0,944` ve `20,7 FPS` başarımını verir.

## 4. Paketle

`tempDir/` yalnızca derleyici ara dosyalarıdır (~86 MB) ve çalışma zamanında gerekmez; hariç tutulmalıdır:

```bash
tar --exclude='artifacts/tempDir' -czf model/tidl_artifacts.tar.gz -C model artifacts
ls -lh model/tidl_artifacts.tar.gz
```

Arşiv yalnızca ~6,2 MB tuttuğu için doğrudan `model/` içinde tutulabilir (50 MB sınırının çok altında). `kurulum.sh`, kurulum aşamasında arşivi `model/artifacts/` altına açar; `src/tespit.py` bu klasör varsa `TIDLExecutionProvider`, yoksa CPU kullanır.

## 5. Kartta doğrula

```bash
sudo su
source /opt/t3-edgeai-env
python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/sonuc.json            # hızlandırıcı
python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/sonuc_cpu.json --arka-uc cpu   # karşılaştırma
```

`calisma_bilgisi.json` içindeki `saglayici` alanı `TIDL` olmalıdır. Ardından jürinin kullandığı betikle tam deneme:

```bash
sudo python3 olcum/calistir.py --takim falcon-dynamics
```
