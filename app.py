# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ctc-forced-aligner>=1.0.2",
#   "flask>=3",
#   "librosa>=0.10.2",
#   "lv-chordia>=1.1",
#   "mlx-whisper; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "numpy",
#   "soundfile",
#   "unidecode",
#   "yt-dlp[default]",
# ]
# ///
"""Music2chords — 유튜브 링크의 음악에서 코드를 따서 보여주는 로컬 웹앱.

실행:  uv run app.py   →  http://localhost:8008
"""

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

# numba가 OpenMP 스레드 풀을 쓰면 파이썬 설치본(Anaconda 등)의 libomp를 따로 불러와
# torch의 libomp와 충돌해 프로세스가 죽는다(OMP Error #15). OpenMP를 안 쓰는 풀로 고정한다.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import chords
import lyrics
import publish

PORT = int(os.environ.get("PORT", 8008))
# 같은 Wi-Fi의 태블릿·휴대폰에서도 열 수 있게 모든 주소에서 받는다. 이 컴퓨터에서만 쓰려면 HOST=127.0.0.1
HOST = os.environ.get("HOST", "0.0.0.0")
MAX_DURATION = 20 * 60  # 초
ROOT = Path(__file__).parent
CACHE = Path.home() / ".cache" / "music2chords"  # iCloud 동기화 폴더 밖에 둔다
CACHE.mkdir(parents=True, exist_ok=True)
SONGS = ROOT / "songs"  # 보관한 곡. 캐시와 달리 다시 분석해도 덮어쓰지 않는다

# 앱에서 실행하면 PATH가 짧을 수 있어 흔한 설치 위치를 더한다
os.environ["PATH"] += os.pathsep + os.pathsep.join(
    ["/opt/homebrew/bin", "/opt/local/bin", "/usr/local/bin", "/opt/anaconda3/bin"]
)

app = Flask(__name__, static_folder=None)
jobs = {}
jobs_lock = threading.Lock()

_ID = r"[A-Za-z0-9_-]{11}"
_URL_PATTERNS = [
    rf"(?:youtube\.com|youtube-nocookie\.com)/watch\?(?:.*&)?v=({_ID})",
    rf"youtu\.be/({_ID})",
    rf"youtube\.com/(?:shorts|embed|live|v)/({_ID})",
]


def video_id(text):
    text = text.strip()
    if re.fullmatch(_ID, text):
        return text
    for pattern in _URL_PATTERNS:
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    return None


def set_job(job_id, **fields):
    with jobs_lock:
        jobs[job_id].update(fields)


def download_audio(vid, workdir):
    """오디오만 받아 22kHz 모노 WAV로 바꾼다. (제목, wav 경로)를 돌려준다."""
    import yt_dlp

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg를 찾을 수 없습니다. `brew install ffmpeg`로 설치해 주세요.")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "src.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"deno": {}, "node": {}},
    }
    url = f"https://www.youtube.com/watch?v={vid}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("is_live"):
            raise ValueError("라이브 방송은 분석할 수 없습니다.")
        if (info.get("duration") or 0) > MAX_DURATION:
            raise ValueError(f"{MAX_DURATION // 60}분보다 긴 영상은 분석하지 않습니다.")
        ydl.process_ie_result(info, download=True)

    src = next(workdir.glob("src.*"))
    wav = workdir / "audio.wav"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(chords.SR), str(wav)],
        check=True,
    )
    return info.get("title") or vid, wav


def run_job(job_id, vid, lyrics_lang):
    workdir = Path(tempfile.mkdtemp(prefix="music2chords-"))
    try:
        set_job(job_id, stage="download")
        title, wav = download_audio(vid, workdir)
        result = chords.analyze(wav, progress=lambda stage: set_job(job_id, stage=stage))
        result.update(id=vid, title=title, lyrics_request=lyrics_lang)
        if lyrics_lang != "off":
            set_job(job_id, stage="lyrics")
            try:
                result["lyrics"] = lyrics.transcribe(wav, lyrics_lang, result["duration"])
            except Exception as exc:  # 가사가 안 돼도 코드표는 보여준다
                result["lyrics_error"] = str(exc) or exc.__class__.__name__
        (CACHE / f"{vid}.json").write_text(json.dumps(result, ensure_ascii=False))
        set_job(job_id, stage="done", result=result, saved=auto_save(result))
    except Exception as exc:  # 사용자에게 그대로 보여준다
        message = str(exc).replace("ERROR: ", "").strip() or exc.__class__.__name__
        set_job(job_id, stage="error", error=message)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)  # 받은 오디오는 남기지 않는다


def write_song(vid, song):
    SONGS.mkdir(exist_ok=True)
    path = SONGS / f"{vid}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(song, ensure_ascii=False))
    os.replace(tmp, path)


def auto_save(result):
    """처음 딴 곡은 바로 내 곡에 보관한다. 이미 보관한 곡은 건드리지 않는다(False)."""
    vid = result["id"]
    if (SONGS / f"{vid}.json").exists():
        return False
    write_song(vid, {**result, "saved_at": time.time()})
    schedule_publish()
    return True


# ---------- 웹(GitHub Pages)에 자동 반영 ----------
sync = {"state": "off" if not (ROOT / ".git").exists() else "idle", "message": "", "at": 0}
_publish_timer = None
_publish_timer_lock = threading.Lock()
_publish_run_lock = threading.Lock()


def schedule_publish(delay=10):
    """조금 기다렸다가 한 번에 올린다. 설정을 연달아 바꿔도 커밋은 하나만 생긴다."""
    global _publish_timer
    if sync["state"] == "off":
        return
    with _publish_timer_lock:
        if _publish_timer:
            _publish_timer.cancel()
        _publish_timer = threading.Timer(delay, publish_now)
        _publish_timer.daemon = True
        _publish_timer.start()
        sync.update(state="pending", message="")


def publish_now():
    def git(*args):
        done = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=120,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},  # 암호를 묻느라 멈추지 않게 한다
        )
        if done.returncode:
            raise RuntimeError((done.stderr or done.stdout).strip().splitlines()[-1][:200])
        return done.stdout

    with _publish_run_lock:
        sync.update(state="running", message="")
        try:
            count = publish.build()  # 가사는 빼고 코드표만 올린다
            git("add", "docs")
            if git("status", "--porcelain", "--", "docs").strip():
                git("commit", "-m", f"곡 갱신 ({count}곡)", "--", "docs")
            git("push")
            sync.update(state="ok", message="", at=time.time())
        except Exception as exc:  # 인터넷이 끊겼거나 로그인이 풀린 경우. 다음 변경 때 다시 시도한다
            sync.update(state="error", message=str(exc) or exc.__class__.__name__, at=time.time())


@app.get("/api/sync")
def sync_status():
    return jsonify(sync)


def cached(vid, lyrics_lang):
    path = CACHE / f"{vid}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return None
    if data.get("version") != chords.ANALYSIS_VERSION:
        return None
    if data.get("lyrics_request") != lyrics_lang or "lyrics_error" in data:
        return None
    return data


def lan_url():
    """같은 Wi-Fi의 다른 기기가 이 앱을 열 주소. 이 컴퓨터에서만 받는 중이거나 연결이 없으면 None."""
    if HOST not in ("0.0.0.0", "::"):
        return None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # 실제로 보내지는 않고, 바깥으로 나갈 때 쓰는 주소만 알아낸다
            ip = s.getsockname()[0]
    except OSError:
        return None
    return None if ip.startswith("127.") else f"http://{ip}:{PORT}"


@app.get("/api/info")
def info():
    return jsonify(lan=lan_url())


@app.get("/")
def index():
    return send_from_directory(ROOT / "static", "index.html")


@app.post("/api/analyze")
def analyze():
    body = request.get_json(silent=True) or {}
    vid = video_id(str(body.get("url", "")))
    if not vid:
        return jsonify(error="유튜브 링크를 알아볼 수 없습니다."), 400

    lyrics_lang = str(body.get("lyrics", "auto"))
    if lyrics_lang != "off" and lyrics_lang not in lyrics.LANGUAGES:
        return jsonify(error="지원하지 않는 가사 언어입니다."), 400

    if not body.get("force") and (SONGS / f"{vid}.json").exists():
        return jsonify(saved=True, id=vid)  # 보관한 곡은 저장해 둔 그대로 연다

    job_id = uuid.uuid4().hex
    hit = None if body.get("force") else cached(vid, lyrics_lang)
    with jobs_lock:
        jobs[job_id] = {"stage": "done", "result": hit, "saved": auto_save(hit)} if hit else {"stage": "queued"}
    if not hit:
        threading.Thread(target=run_job, args=(job_id, vid, lyrics_lang), daemon=True).start()
    return jsonify(job=job_id, id=vid)


@app.get("/api/jobs/<job_id>")
def job(job_id):
    with jobs_lock:
        state = jobs.get(job_id)
        if state is None:
            return jsonify(error="알 수 없는 작업입니다."), 404
        return jsonify(state)


# ---------- 보관한 곡 ----------
def read_song(vid):
    try:
        return json.loads((SONGS / f"{vid}.json").read_text())
    except (OSError, ValueError):
        return None


@app.get("/api/songs")
def list_songs():
    songs = []
    for path in SONGS.glob("*.json"):
        song = read_song(path.stem)
        if song and re.fullmatch(_ID, path.stem):
            songs.append({
                "id": path.stem, "title": song.get("title") or path.stem, "key": song.get("key"),
                "tempo": song.get("tempo"), "duration": song.get("duration"),
                "saved_at": song.get("saved_at", 0),
                "artist": song.get("artist", ""), "song": song.get("song", ""),
            })
    songs.sort(key=lambda s: s["saved_at"], reverse=True)
    return jsonify(songs)


@app.route("/api/songs/<vid>", methods=["GET", "PUT", "DELETE"])
def song(vid):
    if not re.fullmatch(_ID, vid):
        return jsonify(error="알 수 없는 곡입니다."), 404
    path = SONGS / f"{vid}.json"
    if request.method == "DELETE":
        path.unlink(missing_ok=True)
        schedule_publish()
        return jsonify(ok=True)

    current = read_song(vid)
    if request.method == "GET":
        return jsonify(current) if current else (jsonify(error="보관한 곡이 아닙니다."), 404)

    # PUT: result가 오면 분석 결과째 저장하고, 없으면 화면 설정만 고친다
    body = request.get_json(silent=True) or {}
    result = body.get("result")
    if result is not None:
        if not isinstance(result, dict) or not isinstance(result.get("beats"), list):
            return jsonify(error="저장할 분석 결과가 올바르지 않습니다."), 400
        kept = {k: current[k] for k in ("artist", "song") if current and current.get(k) and not result.get(k)}
        current = {**result, **kept, "id": vid, "saved_at": time.time()}  # 직접 적은 가수·곡명은 다시 분석해도 남긴다
    elif current is None:
        return jsonify(error="보관한 곡이 아닙니다."), 404
    if isinstance(body.get("settings"), dict):
        current["settings"] = body["settings"]
    if isinstance(body.get("info"), dict):  # 목록에서 고친 가수·곡명. 비우면 제목에서 다시 짐작한다
        for k in ("artist", "song"):
            value = str(body["info"].get(k) or "").strip()[:100]
            if value:
                current[k] = value
            else:
                current.pop(k, None)
    write_song(vid, current)
    schedule_publish(delay=10 if result is not None else 30)
    return jsonify(ok=True, saved_at=current["saved_at"])


if __name__ == "__main__":
    print(f"\n  Music2chords → http://localhost:{PORT}")
    if lan_url():
        print(f"  같은 Wi-Fi의 다른 기기에서 → {lan_url()}")
    print()
    app.run(host=HOST, port=PORT, threaded=True)
