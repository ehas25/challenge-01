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

- **Kart:** T3 Gemstone O1 (TI AM67A), T3 Gemstone OS Minimal v2026.1.
- **Kamera:** USB (UVC) kamera, MJPG 640×480 (`/dev/video-usb-cam0` ya da `/dev/videoN`). MIPI CSI kamera da `--kaynak` ile kullanılabilir.
- **Sensör:** Kart üstü ICM-20948 IMU (`/dev/spidev0.3`, SPI). Jiroskop ±2000 dps; açılışta 1 sn durağan kalibrasyonla sıfır ofseti çıkarılır. Ek kablolama gerekmez. IMU okunamazsa uygulama IMU'suz çalışmaya devam eder.
- Görüntü çıktısı: tarayıcıdan MJPEG yayını (`--yayin 8081`), pencere (`--goster`) ya da video dosyası (`--cikti`).

Düzenek fotoğrafı ve şeması `docs/` altına eklenecektir.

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

- **Mimari:** YOLO26s (Ultralytics), 9,9 M parametre; giriş boyutu 640×480 (G×Y, sabit), sınıf sayısı 1 (`talon_uav`).
- **Model biçimi:** ONNX (opset 17, IR sürüm 8 — `onnxruntime 1.15` uyumlu), `onnxslim` ile sadeleştirilmiş. Grafik, NMS gerektirmeyen YOLO26 "one2one" kafasının **ham evrişim çıktılarında** kesilmiştir: `kutu0/sinif0/kutu1/sinif1/kutu2/sinif2` (stride 8/16/32). Ayrıca SPPF bloğundaki üç `5×5 stride=1 MaxPool`, matematiksel olarak bit-düzeyinde eşdeğer (`max diff = 0.0`) ikişer `3×3 stride=1 MaxPool`'a bölünerek hızlandırıcıdaki CPU bölünmesi tamamen kaldırılmıştır. Kutu çözümleme (anchor±uzaklık), sigmoid ve eşikleme CPU'da numpy ile yapılır (`src/tespit.py`). Çözümlemenin Ultralytics çıktısıyla uyumu doğrulanmıştır (`training/onnx_dogrula.py`, 40/40).
- **Model dosyaları:** `model/falcon_yolo26s_480x640.onnx` (38,0 MB) ve AM67A TIDL derleme çıktıları `model/tidl_artifacts.tar.gz` (6,2 MB; `kurulum.sh` ile `model/artifacts/` altına açılır). İki dosya da 50 MB altındadır ve doğrudan repoda barındırılır; harici indirme bağlantısı gerekmez.
- **Görev türü:** nesne tespiti (tek sınıf) + çok kareli izleme.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (ek olarak mAP@0.5:0.95, kesinlik ve duyarlılık). Tek sınıflı, tek amaçlı bir tespit görevidir; izleyicinin hedefi yakalayabilmesi için kutunun hedefi doğru kapsaması (IoU ≥ 0.5) yeterlidir, bu yüzden birincil metrik mAP@0.5'tir. Sıkı kutu doğruluğunu gösteren mAP@0.5:0.95 ve işlem noktasındaki (skor ≥ 0.25) kesinlik/duyarlılık ek metriklerde verilir. mAP; COCO tarzı 101 noktalı enterpolasyonla `src/metrik.py` içinde hesaplanır. FPS ve gecikme yan metriktir.
- **Eğitim verisi:** Takımın kendi çektiği ve etiketlediği FPV video kareleri (Ağustos 2026, 5 kaynak video; turuncu model uçak hedefi, kampüs/dış mekân ve iç mekân sahneleri). Yaklaşık 18 bin kare (eğitim 13 801 / doğrulama 2 871 / test 1 458), kutu etiketli, tek sınıf (`talon_uav`), YOLO biçimi; etiketleme Roboflow'da yapıldı. Karelerin yaklaşık %25'i hedefsiz (arka plan) örnektir. Veri seti paylaşılmamıştır; içinde tesadüfen yer alan kişiler nedeniyle yalnızca sıkı yüz filtresinden ve görsel incelemeden geçirilmiş 300 karelik test örneği yayımlanmıştır.
- **Test verisi:** `test-seti/` — eğitim verisinin `test` bölümünden sabit tohumla seçilmiş 300 kare (226 hedefli, 74 hedefsiz; hedefsiz kareler yalnızca renk temelli yanlış alarmları sınamak için turuncu trafik konileri, kapılar ve laboratuvar sandalyeleri içeren zor negatifleri kapsar), 320×240 ve 640×480 JPEG, YOLO etiketli, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) nesne tespiti düzeninde (`siniflar.txt`, `goruntuler/`, `etiketler/`). Kaynak eşlemesi `docs/test_seti_kaynak.csv`. Yüz içerebilecek kareler OpenCV YuNet (eşik 0,3) ile elenmiştir (96 kare). **Sınırlama:** bölümler kare düzeyinde rastgele ayrıldığı için test karelerinin bitişik kareleri eğitimde bulunur; bu nedenle test başarımı yeni bir ortamdaki başarımdan **iyimserdir**. Gerçek ortam başarımı canlı demoda gösterilir.
- **Eğitim süreci:** Kaggle GPU'da COCO ön eğitimli `yolo26s.pt` üzerinden ince ayar: 1280 px, batch 8, 100 epoch hedefi, Ultralytics varsayılan artırmaları (mosaic 1.0, scale 0.5, fliplr 0.5), seed 0; teslim edilen ağırlık 31. epoch kontrol noktasıdır (doğrulama bölümünde mAP@0.5 = 0,971, mAP@0.5:0.95 = 0,672 — 1280 px'te). Betik: `training/egitim.py`. Hızlandırıcı için model 640×480'e indirilmiştir (7,84 GMACs); bu yüzden mAP aşağıdaki gibi biraz düşer.
- **Hızlandırıcıya derleme:** `training/onnx_aktar.py` → `training/tidl_derle.py` (x86 Linux'ta TI `edgeai-tidl-tools 11_00_06_00`, C7x firmware `11_00_00_00`, `onnxruntime-tidl 1.15.0`, `TIDLCompilationProvider`, 8 bit INT8, `accuracy_level=1`, 20 kalibrasyon karesi **eğitim** verisinden, 10 kalibrasyon iterasyonu). Ayrıntı: `training/DERLEME.md`.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA hızlandırıcısında (TIDL):** ONNX grafiğinin tamamı — **360 / 360 düğüm (%100), 1 tek alt grafik** (`subgraph_0_tidl_net.bin`, 12,1 MB, 7,84 GMACs). Derleme optimizasyonu sonrası: 102 Conv, 89 BatchNorm (87 SiLU/Sigmoid birleştirildi), 107 EltWise, 24 Slice, 19 Concat, 6 Pooling (3×3), 4 InnerProduct, 4 Transpose, 2 SoftMax (C2PSA dikkat blokları dahil), 2 Resize. (SPPF `5×5` MaxPool dönüştürülmeden önce 3 MaxPool düğümü CPU'ya düşüp ağı 2 alt grafiğe bölüyordu; `2×(3×3)` dönüşümüyle 0 CPU düğümüne indirildi.)
  - **CPU'da kalan kısım:** ONNX grafiği içinde **0 düğüm**. Yalnızca ağ dışı hafif işlemler CPU'dadır: görüntü okuma + letterbox ön işleme (~1–2 ms), ham kafa çıktısı çözümleme (anchor±uzaklık, sigmoid, eşikleme; numpy ~0,5–0,8 ms) ve canlı modda izleyici + IMU telafisi.
- **Hazır model kullanıldıysa:** Başlangıç ağırlığı Ultralytics `yolo26s.pt` (COCO ön eğitimli), AGPL-3.0; yukarıdaki veriyle ince ayar yapılmıştır.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).

Geliştirme bilgisayarı (PC) sütunları aynı ONNX ve derlenmiş `tidl_artifacts.tar.gz` ile ölçülmüştür; kart sütunları T3-GEM-O1 üzerinde `olcum/calistir.py` çıktısından doldurulacaktır.

| | Geliştirme PC (FP32 CPU, 300 kare) | PC TIDL Emülasyon (INT8, ilk 30 kare*) | T3-GEM-O1 (TIDL INT8, 300 kare) | T3-GEM-O1 (yalnız CPU, 300 kare) |
|---|---|---|---|---|
| mAP@0.5 | 0,933 | 0,921 (aynı 30 kare FP32: 0,992) | kartta ölçülecek | kartta ölçülecek |
| mAP@0.5:0.95 | 0,635 | 0,515 (aynı 30 kare FP32: 0,580) | kartta ölçülecek | kartta ölçülecek |
| Kesinlik / duyarlılık (skor ≥ 0.25, IoU 0.5) | 0,898 / 0,898 | 0,929 / 0,867 (FP32: 1,000 / 0,933) | kartta ölçülecek | kartta ölçülecek |
| FPS | 30,0 | emülasyon (hız kartta ölçülür) | kartta ölçülecek | kartta ölçülecek |
| Gecikme ortalama / p95 (ms) | 33,4 / 36,1 | emülasyon (hız kartta ölçülür) | kartta ölçülecek | kartta ölçülecek |

*\*x86 üzerindeki `TIDLExecutionProvider` bit-doğru C7x yazılım emülatörü çalıştırır (doğruluğu kartla aynıdır, hızı kartı temsil etmez); bu nedenle PC emülasyonunda ilk 30 kareyle 8 bit niceleme doğrulaması yapılmıştır. Tam 300 karelik kart hızı ve doğruluğu T3-GEM-O1 ölçümüyle tabloya eklenecektir.*

Referans: aynı ağırlık 1280 px'te doğrulama bölümünde mAP@0.5 = 0,971; 640×480'e inmek ve 8 bit niceleme yapmak mAP'i sınırlı ölçüde düşürür ancak kartta gerçek zamanlı hız sağlar. Hızlandırıcılı ve CPU'lu çalışma karşılaştırması kart ölçümüyle güncellenecektir.

## Demo videosu

Demo videosu kartta çekildikten sonra bağlantısı buraya eklenecektir (YouTube, 30–90 sn, kesintisiz canlı çalışma).

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST 2026 "Hunter UAV" çalışmasından türetilmiştir. Önceki çalışma: PC'de çalışan, Ultralytics tabanlı YOLO26s hedef dedektörü, BoT-SORT izleyici ve uçuş/görev yazılımı. Bu yarışma kapsamında yeni yapılanlar (yalnızca dedektör ve izleme kısmı alınmıştır; uçuş, görev ve kontrol yazılımı bu repoda **yoktur**):
- Dedektörün hızlandırıcı dostu dışa aktarımı (NMS'siz kafanın ham çıktıları, SPPF `5×5` MaxPool'un bit-düzeyinde eşdeğer `2×(3×3)` dönüşümüyle 360/360 düğümün tek C7x/MMA alt grafiğine alınması, sadeleştirilmiş IR-8 ONNX) ve CPU'da çözümleme hattı (`src/tespit.py`); Ultralytics bağımlılığı çıkarım tarafından tamamen kaldırıldı (yalnızca onnxruntime).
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
