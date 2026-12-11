"""Sign-off takes that end on "Pit". Plain Kokoro (am_fenrir) output; the 'cut' takes are generated with words after
"Pit" (so the name keeps a non-final reading) and trimmed in the quietest point of the pause after it. No pitch edits."""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path.cwd() / "tools" / "video"))
import mastering

VARIANTS = [  # tag, text, speed, cut after "Pit"?
    ("A", "Good luck Pit!!", 0.96, False),
    ("B", "Good luck, Pit!!", 0.96, False),
    ("C", "Good luck, Pit!!", 0.92, False),
    ("D", "Good luck, Pit. We're rooting for you!", 0.96, True),
    ("E", "Good luck, Pit! We're rooting for you!", 0.96, True),
    ("F", "Good luck, Pit! You've got this!", 0.96, True),
    ("G", "Good luck, Pit... we're all rooting for you!", 0.96, True),
    ("H", "Good luck, Pit... we're rooting for you!", 0.96, True),
    ("I", "Good luck, Pit... you've got this!", 0.96, True),
]
SR = 24000
OUT = Path(__file__).resolve().parent / "luck2"
OUT.mkdir(exist_ok=True)


def cut_after_pit(y, wav):
    import mlx_whisper
    words = [w for s in mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-base-mlx",
                                               word_timestamps=True)["segments"] for w in s["words"]]
    i = next(k for k, w in enumerate(words) if w["word"].strip().lower().strip(".,!?").startswith("pit"))
    # Whisper's word boundaries are only approximate, so take the quietest 5 ms step of the audio between the
    # end of the vowel of "Pit" and the next word: the stop closure of its "t", or the pause after it.
    hop = int(0.005 * SR)
    win = int(0.02 * SR)
    s0 = int((words[i]["start"] + 0.06) * SR)
    s1 = int((words[i]["start"] + 0.30) * SR)
    env = np.array([np.sqrt(np.mean(y[p:p + win] ** 2)) for p in range(s0, s1, hop)])
    cut = s0 + int(np.argmin(env)) * hop + win // 2
    out = y[:cut].copy()
    fl = int(0.025 * SR)
    out[-fl:] *= np.linspace(1, 0, fl)
    return out, cut / SR, words[i]["word"], words[i + 1]["word"]


from mlx_audio.tts.utils import load_model
km = load_model("mlx-community/Kokoro-82M-bf16")
for tag, text, speed, cut in VARIANTS:
    y = np.concatenate([np.asarray(r.audio, np.float32) for r in km.generate(text, voice="am_fenrir", speed=speed, lang_code="a")])
    note = ""
    if cut:
        raw = OUT / f"_raw_{tag}.wav"
        sf.write(raw, y, SR)
        y, at, w0, w1 = cut_after_pit(y, raw)
        raw.unlink()
        note = f" | cut at {at:.2f}s between {w0!r} and {w1!r}"
    m = mastering.master_cue_48k(y, SR)
    sf.write(OUT / f"luck2_{tag}.wav", np.column_stack([m, m]), mastering.SR, subtype="PCM_16")
    print(f"luck2_{tag}.wav: {text!r} speed {speed} ({len(m) / mastering.SR:.2f}s){note}")
