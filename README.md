# Music2chords

유튜브 링크의 음악에서 코드(와 가사)를 따서, 영상 재생에 맞춰 보여 주는 로컬 웹앱입니다.

## 실행 (Apple Silicon Mac)

`uv`와 `ffmpeg`가 필요합니다.

```bash
uv run app.py
```

그다음 http://localhost:8008 을 엽니다. 첫 실행은 모델을 받느라 시간이 걸립니다.

## 보관한 곡을 웹에서 보기

"내 곡에 보관"한 곡은 `songs/`에 저장됩니다. 아래를 실행하면 서버 없이 볼 수 있는 `docs/` 폴더가 만들어지고,
푸시하면 GitHub Pages에 반영됩니다. 웹 페이지는 보기 전용입니다.

```bash
python3 publish.py
git add docs && git commit -m "곡 갱신" && git push
```

코드는 소리에서 자동으로 추정한 것이라 틀릴 수 있습니다.
