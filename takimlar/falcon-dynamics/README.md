# Falcon Dynamics — Uçta Hava Aracı Tespiti ve İzleme (YOLO26s + IMU destekli izleyici)

T3-GEM-O1 üzerinde, kamera görüntüsünden hedef insansız hava aracını (turuncu model uçak) YOLO26s ile tespit eden ve kart üstü ICM-20948 IMU'nun jiroskobuyla kamera hareketini telafi ederek izleyen, tamamen çevrimdışı çalışan uçtan uca çözüm.

## Problem ve kullanım senaryosu

Havadaki küçük bir hava aracını (uzak, küçük, arka plana karışan, kamera hızlı dönerken bulanıklaşan) gerçek zamanlı bulup izlemek gerekir. Takımın TEKNOFEST 2026 projesinde bu iş bir dizüstü bilgisayardaki GPU/CPU üzerinde yapılıyordu; araç üzerinde ise ağırlık, güç ve bağlantı kesilmesi riski nedeniyle bulut ya da yer istasyonu desteği güvenilir değildir. Bu çalışma aynı dedektörü kartın hızlandırıcısına (TI C7x/MMA, TIDL) uygun hale getirir ve internet olmadan, kart üzerinde çalıştırır.

Uygulama yalnızca görüntü üzerinde tespit ve iz bilgisi üretir (konum, boyut, kimlik, hız); herhangi bir uçuş ya da kontrol komutu üretmez.

```
kamera (USB, MJPG 640x480) ─► ön işleme (CPU) ─► YOLO26s evrişim gövdesi + kafa (TIDL / C7x-MMA)
                                                          │ 6 ham çıktı (kutu/sınıf x stride 8,16,32)
IMU ICM-20948 (SPI) ──► jiroskop ──┐                      ▼
                                   └─► izleyici ◄── çözümleme + eşik (CPU, numpy) ──► ekran / MJPEG / video
```

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A, 4 çekirdek Cortex-A53 + C7x/MMA 4 TOPS AI hızlandırıcı), T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04.5 LTS, çekirdek `6.12.24-ti`, `t3-gem-o1-edgeai 11.0-3`, `arm-tidl-j722s 11.0.0-2`, `t3-onnxruntime 1.15.0-3`).
- **Kamera:** USB (UVC) kamera (Sonix `0c49:636b`), MJPG 640×480 (`/dev/video2`). Minimal imajda UVC sürücüsü için `sudo apt install kernel-module-uvcvideo-$(uname -r)` gerekir. MIPI CSI kamera da `--kaynak` ile kullanılabilir.
- **Sensör:** Kart üstü ICM-20948 9-eksen IMU (`/dev/spidev0.3`, `SPI_MODE_3`, `WHO_AM_I=0xEA` doğrulandı). Jiroskop ±2000 dps; açılışta 1 sn durağan kalibrasyonla sıfır ofseti çıkarılır. Ek kablolama gerekmez. IMU okunamazsa uygulama IMU'suz çalışmaya devam eder.
- **Bağlantı ve güç:** USB-C (Device + PD, `192.168.7.2` USB Gadget ağı) + J19 Wi-Fi anteni.
- **Görüntü çıktısı:** Tarayıcıdan MJPEG yayını (`--yayin 8081`), pencere (`--goster`) ya da video dosyası (`--cikti`).

Düzenek fotoğrafı `docs/duzenek.jpg` eklendiğinde burada yer alacaktır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# 1) Repoyu al (kurulum aşaması, internet açık)
git clone https://github.com/ehas25/challenge-01.git
cd challenge-01

# 2) Kurulum: jüri betiği (olcum/calistir.py) bunu kendisi yapar.
#    requirements.txt ve apt.txt ek paket içermez; kurulum.sh model/tidl_artifacts.tar.gz
#    arşivini model/artifacts/ altına açar (harici indirme gerekmez).
#    Elle yapmak için:
cd takimlar/falcon-dynamics && bash kurulum.sh && cd ../..

# 3) Edge AI ortamı (hızlandırıcı root yetkisi ister)
sudo su
source /opt/t3-edgeai-env

# 4) Canlı uygulama (kamera -> tespit -> izleme), tarayıcıda http://<kart-ip>:8081
cd takimlar/falcon-dynamics
python3 src/canli.py --kaynak /dev/video-usb-cam0 --yayin 8081
#    video dosyasından: python3 src/canli.py --kaynak video.mp4 --cikti demo.mp4 --imu kapali

# 5) test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim falcon-dynamics
```

`degerlendir.sh`, TIDL artifacts varsa hızlandırıcıyı, yoksa CPU'yu kullanır; hangisinin kullanıldığı `calisma_bilgisi.json` dosyasına yazılır. Aynı test setini CPU ile de koşup karşılaştırma almak için: `FALCON_KARSILASTIR=1 sudo -E python3 olcum/calistir.py --takim falcon-dynamics` (sonuç `cikti/cpu/sonuc.json`).

IMU eksen eşlemesi kameranın karta montajına bağlıdır: `--eksen yaw,pitch,roll` (varsayılan `gz,gx,gy`; ters yön için `-gz`). Görüş açısı `--gorus-acisi` ile verilir.

## Model

- **Mimari:** YOLO26s (Ultralytics), 9,9 M parametre; giriş boyutu 512×384 (G×Y, sabit, 4:3 en-boy oranı), sınıf sayısı 1 (`talon_uav`), aktivasyon `Hardswish`.
- **Model biçimi ve hızlandırıcı uyumu:** ONNX (opset 17, IR sürüm 8 — `onnxruntime 1.15` uyumlu), `onnxslim` ile sadeleştirilmiş. Grafik, NMS gerektirmeyen YOLO26 "one2one" kafasının **ham evrişim çıktılarında** kesilmiştir: `kutu0/sinif0/kutu1/sinif1/kutu2/sinif2` (stride 8/16/32). Gerçek T3-GEM-O1 (AM67A SDK 11.0 / C7x bellenimi `11_00_00_00`) donanım testlerinde iki kritik uyumluluk iyileştirmesi uygulanmıştır:
  1. **SPPF `5×5` MaxPool → `2×(3×3)` MaxPool:** Matematiksel olarak bit-düzeyinde eşdeğer (`max diff = 0.0`) dönüşümle CPU bölünmesi tamamen kaldırıldı.
  2. **`SiLU` → `Hardswish` ince ayarı ve `Mul+Add+Clip+Mul` açılımı:** Gerçek kart üzerinde yürütülen katman izolasyonu testlerinde AM67A C7x çekirdeğinin hem `Sigmoid` tabanlı `SiLU` hem de kaynaşık ONNX `HardSwish` düğümleriyle tam ağda donanım düzeyinde kilitlendiği tespit edildi. Model `nn.Hardswish` ile 640 px'te 6 epoch ince ayarlandı ve dışa aktarımda matematiksel olarak birebir eşdeğer `x * clip(x / 6 + 0.5, 0, 1)` (`Mul+Add+Clip+Mul`, `max diff < 1e-6`) biçimine açıldı; böylece kilitlenme tamamen giderildi ve tüm ağ tek C7x alt grafiğinde yüksek doğrulukla çalıştı.
  Kutu çözümleme (anchor±uzaklık), sigmoid ve eşikleme CPU'da numpy ile yapılır (`src/tespit.py`).
- **Model dosyaları:** `model/falcon_yolo26s_384x512.onnx` (38,0 MB) ve AM67A TIDL derleme çıktıları `model/tidl_artifacts.tar.gz` (6,4 MB; `kurulum.sh` ile `model/artifacts/` altına açılır). İki dosya da 50 MB altındadır ve doğrudan repoda barındırılır; harici indirme bağlantısı gerekmez.
- **Görev türü:** nesne tespiti (tek sınıf) + çok kareli izleme.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (ek olarak mAP@0.5:0.95, kesinlik ve duyarlılık). Tek sınıflı, tek amaçlı bir tespit görevidir; izleyicinin hedefi yakalayabilmesi için kutunun hedefi doğru kapsaması (IoU ≥ 0.5) yeterlidir, bu yüzden birincil metrik mAP@0.5'tir. Sıkı kutu doğruluğunu gösteren mAP@0.5:0.95 ve işlem noktasındaki (skor ≥ 0.25) kesinlik/duyarlılık ek metriklerde verilir. mAP; COCO tarzı 101 noktalı enterpolasyonla `src/metrik.py` içinde hesaplanır. FPS ve gecikme yan metriktir.
- **Eğitim verisi:** Takımın kendi çektiği ve etiketlediği FPV video kareleri (Ağustos 2026, 5 kaynak video; turuncu model uçak hedefi, kampüs/dış mekân ve iç mekân sahneleri). Yaklaşık 18 bin kare (eğitim 13 801 / doğrulama 2 871 / test 1 458), kutu etiketli, tek sınıf (`talon_uav`), YOLO biçimi; etiketleme Roboflow'da yapıldı. Karelerin yaklaşık %25'i hedefsiz (arka plan) örnektir. Veri seti paylaşılmamıştır; içinde tesadüfen yer alan kişiler nedeniyle yalnızca sıkı yüz filtresinden ve görsel incelemeden geçirilmiş 300 karelik test örneği yayımlanmıştır.
- **Test verisi:** `test-seti/` — eğitim verisinin `test` bölümünden sabit tohumla seçilmiş 300 kare (226 hedefli, 74 hedefsiz; hedefsiz kareler yalnızca renk temelli yanlış alarmları sınamak için turuncu trafik konileri, kapılar ve laboratuvar sandalyeleri içeren zor negatifleri kapsar), 320×240 ve 640×480 JPEG, YOLO etiketli, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) nesne tespiti düzeninde (`siniflar.txt`, `goruntuler/`, `etiketler/`). Kaynak eşlemesi `docs/test_seti_kaynak.csv`. Yüz içerebilecek kareler OpenCV YuNet (eşik 0,3) ile elenmiştir (96 kare). **Sınırlama:** bölümler kare düzeyinde rastgele ayrıldığı için test karelerinin bitişik kareleri eğitimde bulunur; bu nedenle test başarımı yeni bir ortamdaki başarımdan **iyimserdir**. Gerçek ortam başarımı canlı demoda gösterilir.
- **Eğitim süreci:** İki aşamalı Kaggle GPU eğitimi (`training/egitim.py`): (1) COCO ön eğitimli `yolo26s.pt` üzerinden 1280 px, batch 8, 31 epoch temel eğitim (doğrulama mAP@0.5 = 0,971); (2) T3-GEM-O1 C7x uyumu için tüm 105 `nn.SiLU` katmanının `nn.Hardswish` ile değiştirilip 640 px, batch 16, 6 epoch (`close_mosaic=2`) ince ayarlanması.
- **Hızlandırıcıya derleme:** `training/onnx_aktar.py` → `training/tidl_derle.py` (x86 Linux'ta TI `edgeai-tidl-tools 11_00_06_00`, C7x firmware `11_00_00_00`, `onnxruntime-tidl 1.15.0`, `TIDLCompilationProvider`, saf 8 bit INT8, `accuracy_level=0`, **eğitim** verisinden 16 kalibrasyon karesi). Ayrıntı: `training/DERLEME.md`.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA hızlandırıcısında (TIDL):** ONNX grafiğinin tamamı — **534 / 534 düğüm (%100), 1 tek alt grafik** (`subgraph_0_tidl_net.bin`, 372 optimize katman: 102 Conv, 89 BatchNorm/Clip, 107 EltWise, 24 Slice, 19 Concat, 6 Pooling (3×3), 4 InnerProduct, 4 Transpose, 2 SoftMax, 2 Resize).
  - **CPU'da kalan kısım:** ONNX grafiği içinde **0 düğüm**. Yalnızca ağ dışı hafif işlemler ARM Cortex-A53 CPU'dadır: görüntü okuma + sıfır-kopyalı 4:3 ön işleme (`cv2.dnn.blobFromImage`, ~11,0 ms), ham kafa çıktısı çözümleme (numpy, ~2,7 ms) ve canlı modda izleyici + IMU telafisi + arka plan MJPEG kodlama.
- **Hazır model kullanıldıysa:** Başlangıç ağırlığı Ultralytics `yolo26s.pt` (COCO ön eğitimli), AGPL-3.0; yukarıdaki veriyle ince ayar yapılmıştır.

## Sonuçlar

Tüm kart ölçümleri gerçek **T3 Gemstone O1** donanımında, `sudo python3 olcum/calistir.py --takim falcon-dynamics` ile tamamen **çevrimdışı** (`unshare --net`) olarak elde edilmiştir (`durum: basarili`, `kurulum: 1,05 sn`, 300 kare toplam süre: `26,61 sn`, `saglayici: TIDL`).

| | T3-GEM-O1 TIDL INT8 (512×384, 300 kare, resmi jüri) | T3-GEM-O1 Yalnız CPU (512×384 FP32, ilk 30 kare*) | Referans FP32 (PC, 512×384, 300 kare) |
|---|---|---|---|
| **mAP@0.5** | **0,944** | 0,968* | 0,964 |
| **mAP@0.5:0.95** | **0,603** | 0,580* | 0,647 |
| **Kesinlik / duyarlılık (skor ≥ 0.25, IoU 0.5)** | **0,899 / 0,867** | 0,824 / 0,933* | 0,856 / 0,947 |
| **FPS (uçtan uca)** | **20,61 FPS** | 0,92 FPS | — |
| **Gecikme ortalama / p95 (ms)** | **48,5 / 50,1 ms** | 1086,0 / 1096,8 ms | — |
| **Salt model çıkarım süresi (ms)** | **34,9 ms** (28,7 FPS) | 1067,8 ms (0,94 FPS) | — |
| **Ön işleme / çözümleme (ms)** | 11,0 / 2,7 ms | 15,8 / 2,4 ms | — |

*\*Kart üzerindeki yalnız ARM Cortex-A53 CPU ölçümü kare başına ~1,09 sn sürdüğü için hız karşılaştırması ilk 30 karede alınmıştır; 300 karelik tam FP32 doğruluk referansı aynı ONNX modeliyle sağ sütunda verilmiştir.*

- **Hızlandırıcı kazanımı (T3-GEM-O1 C7x/MMA vs. ARM Cortex-A53 CPU):** Yalnızca model çıkarımında **30,6× hızlanma** (`1067,8 ms → 34,9 ms`), ön işleme ve çözümleme dahil uçtan uca boru hattında **22,4× hızlanma** (`0,92 FPS → 20,61 FPS`).
- **Çözünürlük–hız ödünleşimi (kartta ölçüldü):** Aynı ağırlıkla `640×480` girişi `mAP@0.5 = 0,953` ve `13,92 FPS` (`71,9 ms`) verirken, `512×384` girişi yalnızca **−0,009 mAP@0.5** farkla hızı **+%48 artırarak 20,61 FPS**'ye (`48,5 ms`) çıkarır; 4:3 en-boy oranı korunduğu için ön işleme kopyasız tek adımda tamamlanır.
- **8 bit niceleme etkisi:** 300 karelik test setinde FP32 referansa kıyasla (`0,964 → 0,944`) yalnızca **−0,020 mAP@0.5** kaybıyla gerçek zamanlı hız elde edilmiştir.
- **Canlı donanım doğrulaması:** Sonix USB kamera (`/dev/video2`, 640×480) + C7x TIDL + kart üstü ICM-20948 IMU (`/dev/spidev0.3`) birlikte canlı olarak çalıştırılmış, laboratuvar ortamında fiziksel turuncu Talon İHA hedefi kırmızı yangın tüpleri gibi zorlu arka plan nesnelerinde yanlış alarm üretmeden başarıyla tespit edilip izlenmiştir.

## Demo videosu

Demo videosu kartta çekildikten sonra bağlantısı buraya eklenecektir (YouTube, 30–90 sn, kesintisiz canlı çalışma).

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST 2026 "Hunter UAV" çalışmasından türetilmiştir. Önceki çalışma: PC'de çalışan, Ultralytics tabanlı YOLO26s hedef dedektörü, BoT-SORT izleyici ve uçuş/görev yazılımı. Bu yarışma kapsamında yeni yapılanlar (yalnızca dedektör ve izleme kısmı alınmıştır; uçuş, görev ve kontrol yazılımı bu repoda **yoktur**):
- Dedektörün hızlandırıcı dostu dışa aktarımı ve donanım uyumluluğu: NMS'siz kafanın ham çıktıları, SPPF `5×5` MaxPool'un `2×(3×3)` dönüşümü, AM67A C7x donanım kilitlenmesini gidermek için `SiLU → Hardswish` ince ayarı ve matematiksel olarak birebir eşdeğer `Mul+Add+Clip+Mul` açılımıyla **534/534 düğümün tek C7x/MMA alt grafiğine alınması** ve CPU'da numpy çözümleme hattı (`src/tespit.py`); Ultralytics bağımlılığı çıkarım tarafından tamamen kaldırıldı.
- TIDL derleme ve kalibrasyon betikleri, kart/CPU otomatik seçimi.
- Kendi mAP değerlendiricisi (`src/metrik.py`), test setinin yüz filtreli üretimi ve `olcum/calistir.py` uyumlu `degerlendir.sh`.
- Kart üstü ICM-20948 IMU sürücüsü (bağımlılıksız SPI) ve jiroskoplu ego-hareket telafisi yapan hafif çok-hedefli izleyici (`src/izleyici.py`); BoT-SORT yerine kartta çalışacak bağımlılıksız bir izleyici.
- Canlı demo uygulaması (MJPEG yayın, video yazma).

## Kullanılan yapay zekâ araçları

Antigravity (Google DeepMind) kod yardımcısı: dışa aktarma, çözümleme, değerlendirme, izleyici ve IMU kodlarının yazımı, test seti üretim betiği ve belgelerin hazırlanmasında kullanıldı. Model eğitimi Ultralytics ile takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** falcon-dynamics
- **Takım Kaptanı:** ehas25
- **Üyeler:** ehas25 (+1 takım üyesi, donanım ve kart testleri — GitHub hesabı yok)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO26 / `yolo26s.pt` (COCO ön eğitimli) — AGPL-3.0. Eğitim ve dışa aktarma betikleri Ultralytics kullanır; çıkarım kodu kullanmaz. Türetilmiş ağırlıklar AGPL-3.0 koşullarına tabidir.
  - ONNX Runtime (MIT; kartta TI'nin TIDL destekli derlemesi), ONNX (Apache-2.0), onnxslim (MIT).
  - Texas Instruments edgeai-tidl-tools / TIDL (TI lisansları; yalnızca derleme için).
  - NumPy (BSD-3), OpenCV (Apache-2.0), Pillow (HPND).
  - OpenCV Zoo YuNet yüz algılayıcı (MIT) — yalnızca test seti üretiminde yüz içeren kareleri elemek için; repoda dağıtılmaz.
  - Eğitim ve test verisi takıma aittir (kendi çekimleri); Roboflow yalnızca etiketleme aracı olarak kullanıldı.
