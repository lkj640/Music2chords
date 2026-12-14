"""노래를 받아써서 시각이 붙은 가사를 만든다.

음성 인식 모델 Whisper(large-v3-turbo)를 Apple Silicon용 MLX로 돌린다.
반주가 섞인 노래라 틀린 단어가 나올 수 있다.

Whisper의 단어 시각은 길게 끄는 노래 음절에서 1초 안팎 어긋나므로, 받아쓴 가사를
CTC 강제 정렬 모델(MMS)로 오디오에 다시 맞춘다.
"""

import os
import subprocess
import re
import sys
import tempfile
from pathlib import Path

MODEL = "mlx-community/whisper-large-v3-turbo"
LANGUAGES = {"auto", "ko", "en", "ja", "zh", "es"}
_NO_SPACE = {"ja", "zh"}  # 띄어쓰기 없이 이어 쓰는 언어

# 강제 정렬은 로마자로 옮겨 맞추는데, 한자는 읽는 법이 언어마다 달라 일본어·중국어는 뺀다
_ALIGN_LANG = {"ko": "kor", "en": "eng", "es": "spa"}
_ALIGN_MODEL = Path.home() / ".cache" / "music2chords" / "aligner.onnx"  # 약 1.2GB, 처음 한 번 받는다
_MAX_DISAGREE = 4.0  # 초. 정렬 시각이 Whisper 시각과 이보다 더 다르면 믿지 않는다
_aligner = None


def _load_aligner():
    global _aligner
    if _aligner is None:
        import ctc_forced_aligner as cfa
        import onnxruntime

        if not _ALIGN_MODEL.exists():
            part = _ALIGN_MODEL.with_suffix(".part")  # 받다가 끊긴 파일을 모델로 쓰지 않게 한다
            part.unlink(missing_ok=True)
            cfa.ensure_onnx_model(str(part), cfa.MODEL_URL)
            os.replace(part, _ALIGN_MODEL)
        _aligner = (cfa, onnxruntime.InferenceSession(str(_ALIGN_MODEL)), cfa.Tokenizer())
    return _aligner


def _align(path, lines, language):
    """각 단어의 시작 시각을 오디오에 맞춰 고치고, 글자마다의 시각도 붙인다. lines를 그 자리에서 바꾼다.

    단어는 [시작 시각, 글, [글자별 시작 시각]]이 된다. 코드가 바뀌는 글자를 짚어 주려면 글자 시각이 필요하다.
    """
    words = [word for line in lines for word in line["words"]]
    cfa, session, tokenizer = _load_aligner()
    chars = [(i, ch) for i, word in enumerate(words) for ch in word[1] if not ch.isspace()]
    tokens, texts = cfa.preprocess_text(
        " ".join(ch for _, ch in chars), romanize=True, language=_ALIGN_LANG[language]
    )
    # 숫자·기호는 맞출 소리가 없으니 빼고, 앞 글자의 시각을 따르게 한다
    kept = [k for k in range(len(chars)) if tokens[2 * k + 1]]
    if len(texts) != 2 * len(chars) or not kept:
        return
    tokens = [t for k in kept for t in tokens[2 * k:2 * k + 2]]
    texts = [t for k in kept for t in texts[2 * k:2 * k + 2]]

    emissions, stride = cfa.generate_emissions(session, cfa.load_audio(str(path)), batch_size=4)
    segments, scores, blank = cfa.get_alignments(emissions, tokens, tokenizer)
    aligned = cfa.postprocess_results(texts, cfa.get_spans(tokens, segments, blank), stride, scores)
    if len(aligned) != len(kept):
        return

    spans = [None] * len(chars)
    for k, item in zip(kept, aligned):
        spans[k] = (float(item["start"]), float(item["end"]))
    last = spans[kept[0]]
    for k in range(len(chars)):
        if spans[k] is None:
            spans[k] = (last[1], last[1]) if k > kept[0] else (last[0], last[0])
        else:
            last = spans[k]
    by_word = [[] for _ in words]
    for (i, _), span in zip(chars, spans):
        by_word[i].append(span)

    # 전주·간주에 붙은 단어는 반주 속 엉뚱한 자리(수십 초 앞)에 놓이기도 한다. 정렬 시각이 Whisper
    # 시각과 많이 다르면서 앞뒤 단어와도 멀리 떨어져 있으면, Whisper 시각을 앞뒤 단어 사이로 끼워 넣어 쓴다.
    rough = [w[0] for w in words]
    ends = [0.0] * len(words)
    for i, word in enumerate(words):
        if not by_word[i]:  # 공백뿐인 단어
            word[0] = words[i - 1][0] if i else word[0]
            ends[i] = ends[i - 1] if i else word[0]
            continue
        start, end = by_word[i][0][0], by_word[i][-1][1]
        after = next((by_word[j][0][0] for j in range(i + 1, len(words)) if by_word[j]), end)
        before, before_end = (words[i - 1][0], ends[i - 1]) if i else (0.0, start)
        alone = after - end > _MAX_DISAGREE or start - before_end > _MAX_DISAGREE
        del word[2:]
        if abs(start - rough[i]) > _MAX_DISAGREE and alone:
            start = max(before, min(rough[i], after))
            end = max(start, min(end, after))
        else:
            word.append([round(t, 2) for t, _ in by_word[i]])
        word[0] = round(start, 2)
        ends[i] = end
    i = 0
    for line in lines:
        i += len(line["words"])
        line["start"] = line["words"][0][0]
        line["end"] = round(max(line["end"], ends[i - 1]), 2)


def _detect_language(mlx_whisper, path, duration):
    """전주에는 목소리가 없는 경우가 많아, 곡 중간 30초로 언어를 판별한다."""
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", str(max(0.0, duration * 0.35)), "-t", "30",
             "-i", str(path), str(clip)],
            check=True,
        )
        return mlx_whisper.transcribe(str(clip), path_or_hf_repo=MODEL, verbose=None)["language"]


# 노래가 없는 구간에서 Whisper가 흔히 지어내는 말(영상 끝인사, 자막 표시 따위)
_FILLER = re.compile(
    r"thank(s| you)( (so|very) much)?( for (watching|listening))?|please subscribe|subtitles? by.*|"
    r"(guitar|piano|drum|sax(ophone)?|instrumental)( solo| music)?|music|applause|"
    r"(시청|들어)\s*(해\s*)?주셔서 감사합니다|감사합니다|구독과 좋아요.*|다음 영상에서 만나요|"
    r"음악|박수|자막.*|ご視聴ありがとうございました|字幕.*"
)
_MIN_WORDS_PER_MINUTE = 6  # 노래가 있는 곡은 보통 분당 13단어 이상. 이보다 드물면 연주곡으로 본다


def drop_fake_lyrics(lines, duration, guessed_language):
    """지어낸 줄을 빼고, 남은 가사가 너무 드물면 연주곡으로 보아 모두 버린다."""
    def filler(text):
        text = re.sub(r"[\[\](){}♪♫*.,!?~\-]+", " ", text).strip().lower()
        return not text or _FILLER.fullmatch(text) is not None

    kept = [line for line in lines if not filler(line["text"])]
    words = sum(len(line["words"]) for line in kept)
    # 사용자가 언어를 직접 골랐으면 가사가 있다고 본 것이므로 드물어도 남긴다
    if guessed_language and words < _MIN_WORDS_PER_MINUTE * max(duration, 30) / 60:
        return []
    return kept


def transcribe(path, language, duration):
    try:
        import mlx_whisper
    except ImportError as exc:
        raise RuntimeError("가사 받아쓰기는 Apple Silicon Mac에서만 지원합니다.") from exc

    guessed = language == "auto"
    if guessed:
        language = _detect_language(mlx_whisper, path, duration)

    result = mlx_whisper.transcribe(
        str(path),
        path_or_hf_repo=MODEL,
        language=language,
        word_timestamps=True,
        condition_on_previous_text=False,   # 앞 줄을 따라 같은 말을 되풀이하는 것을 막는다
        hallucination_silence_threshold=2.0,  # 간주에서 지어낸 가사를 걸러낸다
        verbose=None,
    )

    joiner = "" if language in _NO_SPACE else " "
    lines = []
    for seg in result["segments"]:
        if seg.get("no_speech_prob", 0) > 0.6 or seg.get("avg_logprob", 0) < -1.0:
            continue
        words = [
            [round(float(w["start"]), 2), w["word"].strip()]
            for w in seg.get("words", [])
            if w["word"].strip()
        ]
        if not words:
            continue
        lines.append({
            "start": round(float(seg["start"]), 2),
            "end": round(float(seg["end"]), 2),
            "text": joiner.join(w for _, w in words),
            "words": words,
        })
    heard = bool(lines)
    lines = drop_fake_lyrics(lines, duration, guessed)
    if heard and not lines:
        return {"language": language, "joiner": joiner, "lines": [], "instrumental": True}
    if lines and language in _ALIGN_LANG:
        try:
            _align(path, lines, language)
        except Exception as exc:  # 정렬이 안 돼도 Whisper 시각으로 가사는 보여준다
            print(f"가사 정렬 실패, Whisper 시각을 그대로 씁니다: {exc!r}", file=sys.stderr)
    return {"language": language, "joiner": joiner, "lines": lines}
