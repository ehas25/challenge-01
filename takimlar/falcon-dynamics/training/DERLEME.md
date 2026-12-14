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
source ./setup.sh                  # TI araçlarını ve onnxruntime-tidl paketini indirir/kurar
source ./tidl_tools_setup.sh       # TIDL_TOOLS_PATH, LD_LIBRARY_PATH
```

## 2. Kalibrasyon görüntülerini hazırla (eğitim verisinden)

```bash
python3 training/kalibrasyon_olustur.py --veri <talon_uav_project_final> --hedef kalibrasyon --adet 64
```

## 3. Derle

```bash
python3 training/tidl_derle.py \
    --model model/falcon_yolo26s_480x640.onnx \
    --kalibrasyon kalibrasyon \
    --cikti model/artifacts
```

Doğruluk düşerse (kafa çıktıları 8 bit'te sorun çıkarabilir) kafa katmanlarını 16 bit tutun:

```bash
python3 training/tidl_derle.py ... --cikti-16bit kutu0,sinif0,kutu1,sinif1,kutu2,sinif2
```

Derleme günlüğünde hangi alt grafiklerin TIDL'e verildiğini (`Number of subgraphs`) ve CPU'da kalan düğümleri
görürsünüz; bu bilgiyi README'deki "Hızlandırıcıda / CPU'da çalışan kısım" bölümüne yazın.

## 4. Paketle ve HuggingFace'e yükle

```bash
tar -czf model/tidl_artifacts.tar.gz -C model artifacts
sha256sum model/tidl_artifacts.tar.gz
# dosyayı HuggingFace model deposuna yükleyin, sonra model/indir.txt'ye şu satırı ekleyin:
# tidl_artifacts.tar.gz https://huggingface.co/<kullanici>/<depo>/resolve/main/tidl_artifacts.tar.gz <sha256>
```

`kurulum.sh` kurulum aşamasında arşivi `model/artifacts/` altına açar; `src/tespit.py` bu klasör varsa
hızlandırıcıyı, yoksa CPU'yu kullanır.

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
