"""보관한 곡을 서버 없이 볼 수 있는 웹 폴더(docs/)로 내보낸다. GitHub Pages가 이 폴더를 보여준다.

실행:  python3 publish.py            가사는 빼고 코드표만
       python3 publish.py --lyrics   받아쓴 가사도 포함 (공개 저장소라면 누구나 볼 수 있다)
앱(app.py)은 곡을 보관할 때마다 이 일을 가사 없이 자동으로 하고 커밋·푸시까지 한다.
직접 돌렸다면 git add docs && git commit && git push 하면 웹에 반영된다.
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "docs"


def build(with_lyrics=False):
    """docs/ 를 새로 만들고 내보낸 곡 수를 돌려준다."""
    shutil.rmtree(OUT / "songs", ignore_errors=True)
    (OUT / "songs").mkdir(parents=True)
    shutil.copyfile(ROOT / "static" / "index.html", OUT / "index.html")
    (OUT / ".nojekyll").touch()

    index = []
    for path in sorted((ROOT / "songs").glob("*.json")):
        song = json.loads(path.read_text())
        if not with_lyrics:
            song.pop("lyrics", None)
            song.pop("lyrics_error", None)
        (OUT / "songs" / path.name).write_text(json.dumps(song, ensure_ascii=False))
        index.append({
            "id": path.stem, "title": song.get("title") or path.stem, "key": song.get("key"),
            "tempo": song.get("tempo"), "duration": song.get("duration"),
            "saved_at": song.get("saved_at", 0),
            "artist": song.get("artist", ""), "song": song.get("song", ""),
        })
    index.sort(key=lambda s: s["saved_at"], reverse=True)
    (OUT / "songs" / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    return len(index)


def main():
    with_lyrics = "--lyrics" in sys.argv[1:]
    count = build(with_lyrics)
    print(f"docs/ 에 {count}곡을 내보냈습니다. (가사 {'포함' if with_lyrics else '제외'})")


if __name__ == "__main__":
    main()
