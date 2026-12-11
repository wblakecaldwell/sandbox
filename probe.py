"""Prosody probe: synthesize phrasing variants with the series voice and measure pitch on the target words."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

OUT = Path(__file__).resolve().parent
VARIANTS = {
    "pit": ["Congratulations, Pit.", "Congratulations, Pit!", "Congratulations, [Pit](+2)!", "Congratulations... Pit!",
            "Congratulations, Pit!!", "Well done. Congratulations, Pit!"],
    "almost": ["He almost made that look easy.", "He almost... made that look easy."],
    "luck": ["Good luck, Pit.", "Good luck, Pit!", "Good luck, [Pit](+2)!", "Good luck... Pit!", "Good luck, Pit!!",
             "Good luck out there, Pit!"],
}
TARGET = {"pit": "pit", "almost": "almost", "luck": "pit"}


def f0_track(y, sr):
    import librosa
    f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=300, sr=sr, frame_length=1024, hop_length=240)
    t = np.arange(len(f0)) * 240 / sr
    return t, f0


def semis(f):
    return 12 * np.log2(f / 100.0)


def main():
    from mlx_audio.tts.utils import load_model
    import mlx_whisper
    km = load_model("mlx-community/Kokoro-82M-bf16")
    rows = []
    for group, texts in VARIANTS.items():
        for vi, text in enumerate(texts):
            for speed in (0.96, 1.0, 1.04):
                segs = [np.asarray(r.audio, np.float32) for r in km.generate(text, voice="am_fenrir", speed=speed, lang_code="a")]
                y = np.concatenate(segs)
                sr = 24000
                wav = OUT / f"{group}_{vi}_{speed:.2f}.wav"
                sf.write(wav, y, sr)
                res = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-base-mlx", word_timestamps=True)
                words = [(w["word"].strip(), w["start"], w["end"]) for s in res["segments"] for w in s.get("words", [])]
                t, f0 = f0_track(y, sr)
                def word_stats(w):
                    m = (t >= w[1]) & (t <= w[2]) & ~np.isnan(f0)
                    if m.sum() < 3:
                        return None
                    st = semis(f0[m])
                    k = max(1, len(st) // 3)
                    rms = float(np.sqrt(np.mean(y[int(w[1] * sr):int(w[2] * sr)] ** 2)))
                    return {"mean": float(st.mean()), "first": float(st[:k].mean()), "last": float(st[-k:].mean()),
                            "max": float(st.max()), "dur": w[2] - w[1], "rms": rms}
                stats = [(w[0], word_stats(w)) for w in words]
                tgt = TARGET[group]
                ti = next((i for i, (w, s) in enumerate(stats) if w.lower().strip(".,!?") in (tgt, tgt + "t") and s), None)
                others = [s for i, (w, s) in enumerate(stats) if s and i != ti]
                row = {"group": group, "variant": vi, "text": text, "speed": speed, "heard": res["text"].strip()}
                if ti is not None and others:
                    s = stats[ti][1]
                    row.update({"rise_in_word": round(s["last"] - s["first"], 2),
                                "peak_vs_others": round(s["max"] - max(o["mean"] for o in others), 2),
                                "mean_vs_others": round(s["mean"] - np.mean([o["mean"] for o in others]), 2),
                                "loud_vs_others": round(20 * np.log10(s["rms"] / np.mean([o["rms"] for o in others])), 2),
                                "dur": round(s["dur"], 3)})
                rows.append(row)
                print(json.dumps(row), flush=True)
    (OUT / "probe.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
