#!/usr/bin/env bash
# Kurulum sonrası adım (olcum/calistir.py tarafından çalıştırılır).
# model/tidl_artifacts.tar.gz içindeki AM67A TIDL derleme çıktılarını model/artifacts/ altına açar.
# Bu adımdan sonra proje tamamen çevrimdışı çalışır.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"

if [ -f model/tidl_artifacts.tar.gz ]; then
  rm -rf model/artifacts
  tar -xzf model/tidl_artifacts.tar.gz -C model
  echo "TIDL artifacts açıldı: $(ls model/artifacts | wc -l) dosya"
else
  echo "UYARI: model/tidl_artifacts.tar.gz yok; model yalnızca CPU'da çalışacak" >&2
fi
