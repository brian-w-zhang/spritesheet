"""Assemble the MP3 video: each slide of the deck (1920x1080, rendered from docs/slides/mp3 served on :8765) is shown for
exactly as long as its narration, with the clips cut in:
  slide 5: img/slide05_anim.mp4 (the whole slide, "a red mushroom" drawn step by step from the live sheet; made by
           scripts/deck_mp3_slide5_anim.py), slowed so its 64 steps play once and end ~1 s before the slide does;
  slide 8: img/bank_zoom.mp4 full-screen from the words "Looking through the bank" to the end of the slide
           (it holds on its last frame, the whole bank, if the take is longer than the clip);
  slide 9: img/studio_steps.mp4 over the Studio image (same box as the static image) from the first frame, slowed so it
           plays exactly twice over the slide.
The slide-8 cue comes from the word position in script.md (the take is assumed to be read at an even pace), unless
given with --cue8 in seconds from the start of the trimmed take.

  uv run --with playwright python scripts/build_mp3_video.py AUDIO_DIR [--out video.mp4]
AUDIO_DIR holds one file per slide whose name starts with the slide number: 01_brian.m4a ... 12_mayank.m4a.
Every take is levelled to -18 LUFS on its own (recordings differ by ~20 dB), lightly de-noised (80 Hz high-pass, mild FFT
de-noise), trimmed of leading/trailing silence and given 0.25 s of air on each side; the whole mix is then normalised.
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(ROOT, "docs", "slides", "mp3")
FF = os.environ.get("FFMPEG", "ffmpeg"); FP = FF.replace("ffmpeg", "ffprobe") if "/" in FF else "ffprobe"
STUDIO_BOX = (241, 395, 910, 350)          # x, y, w, h of the Studio image on slide 9 at 1920x1080 (measured from the deck)
CUES = {8: "Looking through the bank"}
PAD = 0.25

def run(*a): subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
def dur(p): return float(subprocess.check_output([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).decode())

def script_sections():
    s = open(os.path.join(DECK, "script.md")).read(); out = {}
    for sec in s.split("\n## ")[1:]:
        head, _, body = sec.partition("\n")
        m = re.match(r"(\d+) · ", head)
        if m: out[int(m.group(1))] = " ".join(re.sub(r"\*\[.*?\]\*", "", body).split())
    return out

def render_slides(dst):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2)
        pg.goto("http://localhost:8765/index.html", wait_until="networkidle"); time.sleep(2)
        secs = pg.locator("section.slide"); n = secs.count()
        for i in range(n):
            secs.nth(i).scroll_into_view_if_needed(); time.sleep(0.3)
            secs.nth(i).screenshot(path=os.path.join(dst, f"slide{i + 1:02d}.png"))
        br.close()
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("--out", default=os.path.join(DECK, "video", "mp3_video.mp4"))
    ap.add_argument("--cue8", type=float)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="mp3vid_")
    n = render_slides(tmp); print("slides rendered:", n, flush=True)
    takes = {int(os.path.basename(f)[:2]): f for f in glob.glob(os.path.join(a.audio, "[0-9][0-9]_*"))}
    missing = [k for k in range(1, n + 1) if k not in takes]
    if missing: sys.exit(f"missing audio for slides {missing}")
    text, segs, report, t_total = script_sections(), [], [], 0.0
    for k in range(1, n + 1):
        wav = os.path.join(tmp, f"a{k:02d}.wav")
        trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
        lvl = os.path.join(tmp, f"l{k:02d}.wav"); pre = "highpass=f=80,afftdn=nr=8:nf=-40"
        # two-pass loudnorm (linear gain): measure, then apply, so every take lands on -18 LUFS
        o = subprocess.run([FF, "-hide_banner", "-i", takes[k], "-af", f"{pre},loudnorm=I=-18:TP=-2:LRA=11:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        m = json.loads(o[o.rindex("{"):o.rindex("}") + 1])
        ln = (f"loudnorm=I=-18:TP=-2:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
              f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
        run(FF, "-y", "-i", takes[k], "-af", f"{pre},{ln}", "-ar", "48000", "-ac", "1", lvl + ".a.wav")
        o = subprocess.run([FF, "-hide_banner", "-nostats", "-i", lvl + ".a.wav", "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        got = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", o)[-1])   # loudnorm can fall short when peaks limit it; top up and limit
        run(FF, "-y", "-i", lvl + ".a.wav", "-af", f"volume={-18 - got:.2f}dB,alimiter=limit=0.89:level=false", lvl)
        run(FF, "-y", "-i", lvl, "-af", f"{trim},areverse,{trim},areverse", "-ar", "48000", "-ac", "1", wav)
        speech = dur(wav); d = speech + 2 * PAD
        img = os.path.join(tmp, f"slide{k:02d}.png"); seg = os.path.join(tmp, f"seg{k:02d}.mp4")
        audio_f = f"[{{a}}:a]adelay={int(PAD * 1000)},apad,atrim=0:{d:.3f}[aout]"
        cue = None
        if k in CUES:
            given = getattr(a, f"cue{k}")
            if given is None:            # word position of the cue phrase, scaled to the take's length
                words = text[k].split(); cw = text[k].split(CUES[k])[0].split()
                given = speech * len(cw) / len(words)
            cue = PAD + given
        if k == 8:
            clip = os.path.join(DECK, "img", "bank_zoom.mp4")
            vf = f"[1:v]scale=1920:1080,setpts=PTS-STARTPTS+{cue:.3f}/TB[c];[0:v][c]overlay=0:0:eof_action=repeat,format=yuv420p[v];" + audio_f.format(a=2)
            ins = ["-i", clip, "-i", wav]
        elif k == 9:
            x, y, w, h = STUDIO_BOX; clip = os.path.join(DECK, "img", "studio_steps.mp4")
            f = (d / 2) / dur(clip)                  # two full passes over the slide
            vf = (f"[1:v]setpts=PTS*{f:.4f},scale={w}:{h}:flags=lanczos,fps=30,tpad=stop_mode=clone:stop_duration=30[c];"
                  f"[0:v][c]overlay={x}:{y},format=yuv420p[v];") + audio_f.format(a=2)
            ins = ["-stream_loop", "1", "-i", clip, "-i", wav]
        elif k == 5:
            clip = os.path.join(DECK, "img", "slide05_anim.mp4")
            f = (d - 1.0) / (dur(clip) - 1.5)      # the clip is 64 steps then a 1.5 s hold; the steps end 1 s before the slide
            vf = f"[1:v]setpts=PTS*{f:.4f},scale=1920:1080,fps=30,tpad=stop_mode=clone:stop_duration=30,format=yuv420p[v];" + audio_f.format(a=2)
            ins = ["-i", clip, "-i", wav]
        else:
            vf = "[0:v]format=yuv420p[v];" + audio_f.format(a=1); ins = ["-i", wav]
        run(FF, "-y", "-loop", "1", "-framerate", "30", "-t", f"{d:.3f}", "-i", img, *ins, "-filter_complex", vf,
            "-map", "[v]", "-map", "[aout]", "-t", f"{d:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-r", "30", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", seg)
        segs.append(seg)
        report.append({"slide": k, "start": round(t_total, 2), "seconds": round(d, 2), "speech": round(speech, 2), "cue": None if cue is None else round(cue, 2)})
        print(f"slide {k:2d}: {d:5.1f} s" + (f"  (clip at {cue:.1f} s)" if cue else ""), flush=True); t_total += d
    lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    run(FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", a.out)
    total = dur(a.out)
    json.dump({"total_seconds": round(total, 2), "slides": report}, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"wrote {a.out}: {total:.1f} s ({int(total // 60)}:{total % 60:04.1f})" + ("  OVER 5:00" if total > 300 else ""))

if __name__ == "__main__":
    main()
