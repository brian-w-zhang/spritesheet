"""Placeholder narration for the MP3 video: macOS `say` reads each section of docs/slides/mp3/script.md at 150 words a
minute, one file per slide (NN_speaker.aiff), so scripts/build_mp3_video.py can be tested before the real takes arrive.

  python3 scripts/mp3_video_tts.py [out_dir]      (default docs/slides/mp3/video/audio_tts)
"""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "slides", "mp3", "video", "audio_tts")
VOICE = {"Brian": "Reed (English (US))", "Sabrina": "Samantha", "Adrian": "Daniel", "Mayank": "Rishi"}

def sections():
    s = open(os.path.join(ROOT, "docs", "slides", "mp3", "script.md")).read()
    for sec in s.split("\n## ")[1:]:
        head, _, body = sec.partition("\n")
        m = re.match(r"(\d+) · .*\((\w+)\)$", head.strip())
        if not m: continue
        text = " ".join(re.sub(r"\*\[.*?\]\*", "", body).split())
        yield int(m.group(1)), m.group(2), text

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n, who, text in sections():
        path = os.path.join(OUT, f"{n:02d}_{who.lower()}.aiff")
        subprocess.run(["say", "-v", VOICE[who], "-r", "150", "-o", path, text], check=True)
        print(path)
