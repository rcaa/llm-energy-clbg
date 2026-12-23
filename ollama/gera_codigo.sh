#!/usr/bin/env bash
# Gera o codigo final a partir dos prompts APROVADOS, usando um modelo gerador
# de codigo local. A lista de aprovados vem de um arquivo (dado, nao codigo).
#
# Uso: ./gera_codigo.sh <problema> <modelo_prompt> <modelo_codigo>
#   ex: ./gera_codigo.sh nbody mistral-7b qwen2.5-coder-7b
#       ./gera_codigo.sh mandelbrot qwen3-1.7b llama3.1-8b
#
# Le a lista: prompts-aprovados/<problema>/<modelo_prompt>.txt
#             (um combo por linha, no formato: <estrategia>/<temp>/<linguagem>)
# Le o prompt: outputs/<problema>/<modelo_prompt>/<combo>.txt
# Salva:       codigo-final/<problema>/<modelo_codigo>/<combo_dir>/<problema>.<ext>
#              codigo-final/<problema>/<modelo_codigo>/<combo_dir>/<problema>.raw.txt
#              codigo-final/<problema>/<modelo_codigo>/<combo_dir>/<problema>.meta.json
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -ne 3 ]; then
  echo "Uso: $0 <problema> <modelo_prompt> <modelo_codigo>"
  echo "  ex: $0 nbody mistral-7b qwen2.5-coder-7b"
  exit 1
fi

PROBLEMA="$1"
MODELO_PROMPT="$2"
MODELO_CODIGO="$3"

# Aceita tanto nome com hifen quanto com dois-pontos (ex.: llama3.1:8b -> llama3.1-8b)
MODELO_CODIGO="${MODELO_CODIGO//:/-}"

# Detecta interpretador Python funcional (compativel com Linux e Windows Git Bash)
if command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1 && python -c "import sys" >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "ERRO: Python 3 nao encontrado no PATH."
  exit 1
fi

EXTRATOR="scripts/extrair_codigo.py"
[ -f "$EXTRATOR" ] || { echo "ERRO: extrator nao encontrado: $EXTRATOR"; exit 1; }

PROMPTS_DIR="outputs/${PROBLEMA}/${MODELO_PROMPT}"
OUT_ROOT="codigo-final/${PROBLEMA}/${MODELO_CODIGO}"
APROVADOS="prompts-aprovados/${PROBLEMA}/${MODELO_PROMPT}.txt"
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
OLLAMA_HOST="${OLLAMA_HOST%/}"
API="${OLLAMA_HOST}/api/generate"
API_TAGS="${OLLAMA_HOST}/api/tags"

[ -f "$APROVADOS" ] || { echo "ERRO: lista de aprovados nao existe: $APROVADOS"; exit 1; }

# Confere que o Ollama esta ativo e os modelos -temp0/-temp07 existem antes de comecar
INSTALADOS="$(curl -sf "$API_TAGS" \
  | "$PYTHON_BIN" -c "import json,sys; print('\n'.join(m['name'].split(':')[0] for m in json.load(sys.stdin)['models']))")" \
  || { echo "ERRO: Ollama nao respondeu em ${API_TAGS}"; exit 1; }

for m in "${MODELO_CODIGO}-temp0" "${MODELO_CODIGO}-temp07"; do
  grep -qxF "$m" <<< "$INSTALADOS" || {
    echo "ERRO: modelo nao instalado no Ollama: ${m}"
    echo "Crie-o com: ollama create ${m} -f modelfiles/gera-codigo-final/${MODELO_CODIGO}/Modelfile-${m##*-}"
    exit 1
  }
done

declare -A EXT=( [cpp]=cpp [java]=java [python]=py )

# O '|| [ -n "$combo" ]' garante que a ULTIMA linha seja processada mesmo quando
# o arquivo nao termina com quebra de linha (senao o 'read' a descarta no EOF).
while read -r combo || [ -n "$combo" ]; do
  combo="$(printf '%s' "$combo" | tr -d '[:space:]')"   # tira espacos/CR sobrando
  [ -z "$combo" ] && continue
  case "$combo" in \#*) continue ;; esac      # ignora comentarios

  case "$combo" in
    */temp_0/*)   MODEL="${MODELO_CODIGO}-temp0"  ;;
    */temp_0.7/*) MODEL="${MODELO_CODIGO}-temp07" ;;
    *) echo "!! combo sem temperatura reconhecida: $combo"; continue ;;
  esac

  lang="${combo##*/}"
  ext="${EXT[$lang]:-txt}"

  src="${PROMPTS_DIR}/${combo}.txt"
  [ -f "$src" ] || { echo "!! prompt nao encontrado: $src"; continue; }

  out_dir="${OUT_ROOT}/$(dirname "$combo")"
  mkdir -p "$out_dir"
  dst="${out_dir}/${PROBLEMA}.${ext}"
  raw_dst="${out_dir}/${PROBLEMA}.raw.txt"
  meta_dst="${out_dir}/${PROBLEMA}.meta.json"

  echo ">> ${combo}  ->  ${dst}  (${MODEL})"

  SEED_ARGS=()
  if [ -n "${SEED:-}" ]; then
    SEED_ARGS=(--seed "$SEED")
  fi

  "$PYTHON_BIN" "$EXTRATOR" build-request \
    --model "$MODEL" \
    --lang "$lang" \
    --prompt-file "$src" \
    "${SEED_ARGS[@]}" \
    | curl -sfS "$API" -d @- \
    | "$PYTHON_BIN" "$EXTRATOR" process-response \
      --lang "$lang" \
      --code-out "$dst" \
      --raw-out "$raw_dst" \
      --meta-out "$meta_dst" \
      "${SEED_ARGS[@]}"
done < "$APROVADOS"

echo "OK. Codigo em ${OUT_ROOT}/"
