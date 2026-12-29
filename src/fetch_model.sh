#!/bin/zsh
# Resumable model fetch. The HF client stalls on this connection and gives up silently;
# curl -C - resumes from wherever the last attempt died, so a stall costs seconds, not the file.
#   ./src/fetch_model.sh mlx-community/Meta-Llama-3-8B-Instruct-4bit models/llama3-8b-4bit
REPO=${1:-mlx-community/Meta-Llama-3-8B-Instruct-4bit}
DEST=${2:-models/llama3-8b-4bit}
mkdir -p "$DEST"
FILES=$(curl -s "https://huggingface.co/api/models/$REPO" \
  | python3 -c "import json,sys;print(' '.join(f['rfilename'] for f in json.load(sys.stdin)['siblings'] if not f['rfilename'].endswith(('.md','.gitattributes'))))")
echo "files: $FILES"
for f in ${=FILES}; do
  url="https://huggingface.co/$REPO/resolve/main/$f"
  want=$(curl -sIL "$url" | awk 'tolower($1)=="content-length:"{v=$2} END{gsub(/\r/,"",v); print v}')
  for attempt in {1..400}; do
    have=$(stat -f%z "$DEST/$f" 2>/dev/null || echo 0)
    [[ -n "$want" && "$have" -ge "$want" ]] && { echo "$f complete ($have B)"; break; }
    curl -sL --retry 5 --retry-delay 3 --speed-limit 1000 --speed-time 30 -C - -o "$DEST/$f" "$url"
    sleep 2
  done
done
echo "DONE $(du -sh $DEST | cut -f1)"
