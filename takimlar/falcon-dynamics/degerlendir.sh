#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bu dosyayı internetsiz ve süre sınırıyla çalıştırır.
# Modeli test-seti/ ile çalıştırır, $CIKTI_DIZINI/sonuc.json yazar (mAP@0.5, FPS, gecikme).
# Ortam değişkenleri (calistir.py tanımlar): TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
#
# Ek (isteğe bağlı): FALCON_KARSILASTIR=1 verilirse aynı test seti yalnızca CPU ile de çalıştırılır
# ve $CIKTI_DIZINI/cpu/sonuc.json yazılır (README'deki hızlandırıcı-CPU karşılaştırması için).
set -euo pipefail

cd "${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"
mkdir -p "$CIKTI_DIZINI"

# Hızlandırıcı (TIDL) varsa kullanılır, yoksa CPU'ya düşülür; hangisinin kullanıldığı
# $CIKTI_DIZINI/calisma_bilgisi.json dosyasına yazılır.
python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"

if [ "${FALCON_KARSILASTIR:-0}" = "1" ]; then
  mkdir -p "$CIKTI_DIZINI/cpu"
  python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/cpu/sonuc.json" --arka-uc cpu
fi
