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
- **Kamera:** USB (UVC) kamera, MJPG 640×480 (`/dev/video-usb-cam0` ya da `/dev/videoN`). MIPI CSI kamera de `--kaynak` ile kullanılabilir.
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

# 2) Kurulum: jüri betiği bunu kendisi yapar. requirements.txt ve apt.txt ek paket içermez;
#    model/indir.txt'deki TIDL derleme çıktıları indirilir (SHA256 doğrulanır) ve kurulum.sh arşivi açar.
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
- **Model biçimi:** ONNX (opset 17), `onnxslim` ile sadeleştirilmiş. Grafik, NMS gerektirmeyen YOLO26 "one2one" kafasının **ham evrişim çıktılarında** kesilmiştir: `kutu0/sinif0/kutu1/sinif1/kutu2/sinif2` (stride 8/16/32). Kutu çözümleme (anchor±uzaklık), sigmoid ve eşikleme CPU'da numpy ile yapılır (`src/tespit.py`). Çözümlemenin Ultralytics çıktısıyla uyumu 60/60 görüntüde doğrulanmıştır (`training/onnx_dogrula.py`).
- **Model dosyaları:** `model/falcon_yolo26s_480x640.onnx` (38 MB, repoda). TIDL derleme çıktıları (`tidl_artifacts.tar.gz`) HuggingFace'te barındırılır ve `model/indir.txt` ile indirilir.
- **Görev türü:** nesne tespiti (tek sınıf) + çok kareli izleme.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (ek olarak mAP@0.5:0.95, kesinlik ve duyarlılık). Tek sınıflı, tek amaçlı bir tespit görevidir; izleyicinin hedefi yakalayabilmesi için kutunun hedefi doğru kapsaması (IoU ≥ 0.5) yeterlidir, bu yüzden birincil metrik mAP@0.5'tir. Sıkı kutu doğruluğunu gösteren mAP@0.5:0.95 ve işlem noktasındaki (skor ≥ 0.25) kesinlik/duyarlılık ek metriklerde verilir. mAP; COCO tarzı 101 noktalı enterpolasyonla `src/metrik.py` içinde hesaplanır (Ultralytics `val` ile aynı test setinde mAP@0.5 farkı ≈ 1,6 puan: 0,922 / 0,939). FPS ve gecikme yan metriktir.
- **Eğitim verisi:** Takımın kendi çektiği ve etiketlediği FPV video kareleri (Ağustos 2026, 5 kaynak video; turuncu model uçak hedefi, kampüs/dış mekân ve iç mekân sahneleri). Yaklaşık 18 bin kare (eğitim 13 801 / doğrulama 2 871 / test 1 458), kutu etiketli, tek sınıf (`talon_uav`), YOLO biçimi; etiketleme Roboflow'da yapıldı. Karelerin yaklaşık %25'i hedefsiz (arka plan) örnektir. Veri seti paylaşılmamıştır; içinde tesadüfen yer alan kişiler nedeniyle yalnızca yüz filtresinden ve gözle denetimden geçirilmiş 300 karelik test örneği yayımlanmıştır.
- **Test verisi:** `test-seti/` — eğitim verisinin `test` bölümünden sabit tohumla seçilmiş 300 kare (232 hedefli, 68 hedefsiz), 320×240 ve 640×480 JPEG, YOLO etiketli, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) nesne tespiti düzeninde (`siniflar.txt`, `goruntuler/`, `etiketler/`). Kaynak eşlemesi `docs/test_seti_kaynak.csv`. Yüz içerebilecek kareler OpenCV YuNet ile elenmiştir (45 kare). **Sınırlama:** bölümler kare düzeyinde rastgele ayrıldığı için test karelerinin bitişik kareleri eğitimde bulunur; bu nedenle test başarımı yeni bir ortamdaki başarımdan **iyimserdir**. Gerçek ortam başarımı canlı demoda gösterilir.
- **Eğitim süreci:** Kaggle GPU'da COCO ön eğitimli `yolo26s.pt` üzerinden ince ayar: 1280 px, batch 8, 100 epoch hedefi, Ultralytics varsayılan artırmaları (mosaic 1.0, scale 0.5, fliplr 0.5), seed 0; teslim edilen ağırlık 31. epoch kontrol noktasıdır (doğrulama bölümünde mAP@0.5 = 0,971, mAP@0.5:0.95 = 0,672 — 1280 px'te). Betik: `training/egitim.py`. Hızlandırıcı için model 640×480'e indirilmiştir (kart hızı için); bu yüzden mAP aşağıdaki gibi biraz düşer.
- **Hızlandırıcıya derleme:** `training/onnx_aktar.py` (dışa aktarma) → `training/tidl_derle.py` (x86 Linux'ta TI `edgeai-tidl-tools` + `TIDLCompilationProvider`, 8 bit, 64 kalibrasyon karesi **eğitim** verisinden). Ayrıntı: `training/DERLEME.md`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Hızlandırıcıya (C7x/MMA, TIDL) verilmesi hedeflenen kısım modelin tamamı: backbone, neck ve tespit kafasındaki ~100 evrişim, SiLU (Sigmoid+Mul), Add, Concat, MaxPool, Resize/upsample ve Split. Dikkat bloğundaki (C2PSA) MatMul/Softmax/Transpose/Reshape düğümleri TIDL sürümüne göre CPU'ya düşebilir. CPU'da kalan işler: görüntü okuma/letterbox, kutu çözümleme + sigmoid + eşikleme (numpy, ~0,5 ms), izleyici. Kesin katman dağılımı kartta derleme günlüğünden doğrulanıp bu bölüme yazılacaktır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlığı Ultralytics `yolo26s.pt` (COCO ön eğitimli), AGPL-3.0; yukarıdaki veriyle ince ayar yapılmıştır.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).

Aşağıdaki ilk sütun geliştirme bilgisayarında (Windows, onnxruntime CPU, 16 çekirdek) aynı ONNX modeliyle ölçülmüştür; kart sütunu T3-GEM-O1 üzerinde `olcum/calistir.py` çıktısından doldurulacaktır.

| | Geliştirme PC'si (CPU) | T3-GEM-O1 (TIDL) | T3-GEM-O1 (yalnız CPU) |
|---|---|---|---|
| mAP@0.5 | 0,922 | kartta ölçülecek | kartta ölçülecek |
| mAP@0.5:0.95 | 0,640 | kartta ölçülecek | kartta ölçülecek |
| Kesinlik / duyarlılık (skor ≥ 0.25, IoU 0.5) | 0,886 / 0,901 | kartta ölçülecek | kartta ölçülecek |
| FPS | 17,2 | kartta ölçülecek | kartta ölçülecek |
| Gecikme ortalama / p95 (ms) | 58,1 / 84,5 | kartta ölçülecek | kartta ölçülecek |

Referans: aynı ağırlık 1280 px'te doğrulama bölümünde mAP@0.5 = 0,971; 640×480'e inmek mAP'i düşürür ancak kartta gerçek zamanlı hız için gereklidir. Hızlandırıcılı ve CPU'lu çalışmanın doğruluk farkı 8 bit niceleme kaynaklıdır; hız kazanımı kart ölçümüyle bu tabloya eklenecektir.

## Demo videosu

Demo videosu kartta çekildikten sonra bağlantısı buraya eklenecektir (YouTube, 30–90 sn, kesintisiz canlı çalışma).

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST 2026 "Hunter UAV" çalışmasından türetilmiştir. Önceki çalışma: PC'de çalışan, Ultralytics tabanlı YOLO26s hedef dedektörü, BoT-SORT izleyici ve uçuş/görev yazılımı. Bu yarışma kapsamında yeni yapılanlar (yalnızca dedektör ve izleme kısmı alınmıştır; uçuş, görev ve kontrol yazılımı bu repoda **yoktur**):
- Dedektörün hızlandırıcı dostu dışa aktarımı (NMS'siz kafanın ham çıktıları, sadeleştirilmiş ONNX) ve CPU'da çözümleme hattı (`src/tespit.py`); Ultralytics bağımlılığı çıkarım tarafından tamamen kaldırıldı (yalnızca onnxruntime).
- TIDL derleme ve kalibrasyon betikleri, kart/CPU otomatik seçimi.
- Kendi mAP değerlendiricisi (`src/metrik.py`), test setinin yüz filtreli üretimi ve `olcum/calistir.py` uyumlu `degerlendir.sh`.
- Kart üstü ICM-20948 IMU sürücüsü (bağımlılıksız SPI) ve jiroskoplu ego-hareket telafisi yapan hafif çok-hedefli izleyici (`src/izleyici.py`); BoT-SORT yerine kartta çalışacak bağımlılıksız bir izleyici.
- Canlı demo uygulaması (MJPEG yayın, video yazma).

## Kullanılan yapay zekâ araçları

Antigravity (Google DeepMind) kod yardımcısı: dışa aktarma, çözümleme, değerlendirme, izleyici ve IMU kodlarının yazımı, test seti üretim betiği ve belgelerin hazırlanmasında kullanıldı. Model eğitimi Ultralytics ile takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** falcon-dynamics
- **Takım Kaptanı:** ehas25
- **Üyeler:** [üyelerin GitHub kullanıcı adları eklenecek]
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO26 / `yolo26s.pt` (COCO ön eğitimli) — AGPL-3.0. Eğitim ve dışa aktarma betikleri Ultralytics kullanır; çıkarım kodu kullanmaz. Türetilmiş ağırlıklar AGPL-3.0 koşullarına tabidir.
  - ONNX Runtime (MIT; kartta TI'nin TIDL destekli derlemesi), ONNX (Apache-2.0), onnxslim (MIT).
  - Texas Instruments edgeai-tidl-tools / TIDL (TI lisansları; yalnızca derleme için).
  - NumPy (BSD-3), OpenCV (Apache-2.0), Pillow (HPND).
  - OpenCV Zoo YuNet yüz algılayıcı (MIT) — yalnızca test seti üretiminde yüz içeren kareleri elemek için; repoda dağıtılmaz.
  - Eğitim ve test verisi takıma aittir (kendi çekimleri); Roboflow yalnızca etiketleme aracı olarak kullanıldı.
