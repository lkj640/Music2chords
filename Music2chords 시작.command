#!/bin/bash
# 더블클릭하면 Music2chords 서버를 켜고 브라우저로 엽니다.
# 이 창을 닫으면 서버도 꺼집니다.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/opt/anaconda3/bin:$PATH"
PORT="${PORT:-8008}"
URL="http://localhost:$PORT"

if curl -s -o /dev/null --max-time 2 "$URL/api/songs"; then
  echo "Music2chords가 이미 켜져 있습니다. 브라우저로 엽니다."
  open "$URL"
  exit 0
fi

if ! command -v uv >/dev/null; then
  echo "uv를 찾을 수 없습니다. https://docs.astral.sh/uv/ 를 보고 설치해 주세요."
  read -r -p "Enter를 누르면 닫습니다."
  exit 1
fi

# 서버가 응답하기 시작하면 브라우저를 연다
(
  for _ in $(seq 1 120); do
    sleep 1
    if curl -s -o /dev/null --max-time 2 "$URL/api/songs"; then open "$URL"; exit 0; fi
  done
) &

echo "Music2chords를 켭니다. 끄려면 이 창을 닫거나 Control+C를 누르세요."
uv run app.py
echo
read -r -p "서버가 멈췄습니다. Enter를 누르면 닫습니다."
