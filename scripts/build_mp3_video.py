"""Assemble the MP3 video: each slide of the deck (1920x1080, docs/slides/mp3 served on :8765) is shown for exactly as long
as its narration, animated in the deck itself by scripts/mp3_anim.js (sprites fill in patch by patch, bars grow, numbers
count up, the loss curve draws; all settle within a few seconds and then hold; on the last slide four hand-drawn sprites of
the team fill in and wave for the final ~9 s), plus three recorded clips:
  slide 3: the seven generations fill in one by one, synced to the narration ("Four ...", "Five ...", "Six ...", "And seven")
  slide 5: img/slide05_anim.mp4 (the whole slide, "red mushroom" drawn step by step from the live sheet; made by
           scripts/deck_mp3_slide5_anim.py), slowed so its 64 steps play once and end ~1 s before the slide does;
  slide 8: img/bank_zoom.mp4 full-screen from the words "Looking through the bank" to the end of the slide;
  slide 9: img/studio_steps.mp4 over the Studio image (same box as the static image), slowed to play exactly twice.
Cue times: each phrase's word position in script.md, scaled to the take, then snapped to the nearest pause in the take
(ffmpeg silencedetect) when one is within 0.8 s; phrases with no pause nearby are interpolated between snapped neighbours.
--cue8 overrides the slide-8 cue (seconds from the start of the trimmed take).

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
PHRASES = {3: ["Four picks", "Five leverages", "Six learns", "And seven"], 8: ["Looking through the bank"]}
PAD, FPS = 0.25, 30
X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p", "-r", str(FPS)]

def run(*a): subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
def dur(p): return float(subprocess.check_output([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).decode())

def script_sections():
    s = open(os.path.join(DECK, "script.md")).read(); out = {}
    for sec in s.split("\n## ")[1:]:
        head, _, body = sec.partition("\n")
        m = re.match(r"(\d+) · ", head)
        if m: out[int(m.group(1))] = " ".join(re.sub(r"\*\[.*?\]\*", "", body).split())
    return out

def level_and_trim(src, tmp, k):
    pre, trim = "highpass=f=80,afftdn=nr=8:nf=-40", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
    a, b, wav = (os.path.join(tmp, f"{x}{k:02d}.wav") for x in "abw")
    # two-pass loudnorm (linear gain), then a measured top-up and a limiter: every take lands on -18 LUFS
    o = subprocess.run([FF, "-hide_banner", "-i", src, "-af", f"{pre},loudnorm=I=-18:TP=-2:LRA=11:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = json.loads(o[o.rindex("{"):o.rindex("}") + 1])
    ln = (f"loudnorm=I=-18:TP=-2:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    run(FF, "-y", "-i", src, "-af", f"{pre},{ln}", "-ar", "48000", "-ac", "1", a)
    o = subprocess.run([FF, "-hide_banner", "-nostats", "-i", a, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    got = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", o)[-1])
    run(FF, "-y", "-i", a, "-af", f"volume={-18 - got:.2f}dB,alimiter=limit=0.89:level=false", b)
    run(FF, "-y", "-i", b, "-af", f"{trim},areverse,{trim},areverse", "-ar", "48000", "-ac", "1", wav)
    return wav

def phrase_cues(wav, text, phrases):
    """Start time (s, in the trimmed take) of each phrase: word position, snapped to a pause end within 0.8 s."""
    o = subprocess.run([FF, "-hide_banner", "-nostats", "-i", wav, "-af", "silencedetect=noise=-30dB:d=0.08", "-f", "null", "-"], capture_output=True, text=True).stderr
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", o)]
    T, words = dur(wav), text.split(); N = len(words)
    idx = [len(text.split(p)[0].split()) for p in phrases]
    est = [T * i / N for i in idx]
    snap = [min((e for e in ends if abs(e - x) < 0.8), key=lambda e: abs(e - x), default=None) for x in est]
    out = []
    for j, (i, s) in enumerate(zip(idx, snap)):
        if s is not None: out.append(s); continue
        a_t, a_i = (out[-1], idx[j - 1]) if j else (0.0, 0)                       # previous anchor
        nb = next(((snap[q], idx[q]) for q in range(j + 1, len(idx)) if snap[q] is not None), (T, N))
        out.append(a_t + (nb[0] - a_t) * (i - a_i) / max(1, nb[1] - a_i))
    return out, [s is not None for s in snap]

def render_slides(tmp, cues):
    """Frames of every slide, animated: tmp/sKK/f0000.png ... until it stops moving. Returns {k: frame count}."""
    from playwright.sync_api import sync_playwright
    n_frames = {}
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2)
        pg.goto("http://localhost:8765/index.html", wait_until="networkidle"); time.sleep(2)
        pg.add_script_tag(path=os.path.join(ROOT, "scripts", "mp3_anim.js"))
        end = {int(k): v for k, v in pg.evaluate("(c) => ANIM.init(c)", {str(k): v for k, v in cues.items()}).items()}
        secs = pg.locator("section.slide")
        for i in range(secs.count()):
            k = i + 1; d = os.path.join(tmp, f"s{k:02d}"); os.makedirs(d, exist_ok=True)
            secs.nth(i).scroll_into_view_if_needed(); time.sleep(0.2)
            n = int(end.get(k, 0) * FPS) + 2 if k != 5 else 1
            for f in range(n):
                pg.evaluate(f"ANIM.set({k}, {f / FPS})")
                secs.nth(i).screenshot(path=os.path.join(d, f"f{f:04d}.png"))
            n_frames[k] = n; print(f"slide {k:2d}: {n} frames", flush=True)
        br.close()
    return n_frames

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("--out", default=os.path.join(DECK, "video", "mp3_video.mp4"))
    ap.add_argument("--cue8", type=float)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="mp3vid_")
    takes = {int(os.path.basename(f)[:2]): f for f in glob.glob(os.path.join(a.audio, "[0-9][0-9]_*"))}
    n = 12
    missing = [k for k in range(1, n + 1) if k not in takes]
    if missing: sys.exit(f"missing audio for slides {missing}")
    text, wavs, D, cues, report = script_sections(), {}, {}, {}, []
    for k in range(1, n + 1):
        wavs[k] = level_and_trim(takes[k], tmp, k); D[k] = dur(wavs[k]) + 2 * PAD
    c3, ok3 = phrase_cues(wavs[3], text[3], PHRASES[3])
    first = [PAD + c for c in c3]                                  # Mosaic 4..7 at "Four", "Five", "Six", "And seven"
    cues[3] = [0.3 + j * (first[0] - 0.6) / 3 for j in range(3)] + first   # 1..3 quickly, during "... ended on version three"
    cues[12] = [max(1.0, D[12] - 9.0), D[12]]                       # the team appears and waves for the last ~9 s
    c8, ok8 = phrase_cues(wavs[8], text[8], PHRASES[8])
    cue8 = PAD + (a.cue8 if a.cue8 is not None else c8[0])
    print("slide 3 cues:", [round(x, 2) for x in cues[3]], "snapped to a pause:", ok3, flush=True)
    print(f"slide 8 cue: {cue8:.2f} s, snapped: {ok8[0]}", flush=True)
    frames = render_slides(tmp, cues)
    segs, t_total = [], 0.0
    for k in range(1, n + 1):
        d, wav, seg = D[k], wavs[k], os.path.join(tmp, f"seg{k:02d}.mp4")
        base = ["-framerate", str(FPS), "-i", os.path.join(tmp, f"s{k:02d}", "f%04d.png")]
        hold = f"tpad=stop_mode=clone:stop_duration={d + 1:.3f}"
        audio_f = f"[{{a}}:a]adelay={int(PAD * 1000)},apad,atrim=0:{d:.3f}[aout]"
        if k == 5:
            clip = os.path.join(DECK, "img", "slide05_anim.mp4"); f = (d - 1.0) / (dur(clip) - 1.5)   # 64 steps then a 1.5 s hold
            vf = f"[1:v]setpts=PTS*{f:.4f},scale=1920:1080,fps={FPS},tpad=stop_mode=clone:stop_duration=60,format=yuv420p[v];" + audio_f.format(a=2)
            ins = base + ["-i", clip, "-i", wav]
        elif k == 8:
            clip = os.path.join(DECK, "img", "bank_zoom.mp4")
            vf = (f"[0:v]{hold}[b];[1:v]scale=1920:1080,setpts=PTS-STARTPTS+{cue8:.3f}/TB[c];"
                  f"[b][c]overlay=0:0:eof_action=repeat,format=yuv420p[v];") + audio_f.format(a=2)
            ins = base + ["-i", clip, "-i", wav]
        elif k == 9:
            x, y, w, h = STUDIO_BOX; clip = os.path.join(DECK, "img", "studio_steps.mp4"); f = (d / 2) / dur(clip)   # two passes
            vf = (f"[0:v]{hold}[b];[1:v]setpts=PTS*{f:.4f},scale={w}:{h}:flags=lanczos,fps={FPS},tpad=stop_mode=clone:stop_duration=30[c];"
                  f"[b][c]overlay={x}:{y},format=yuv420p[v];") + audio_f.format(a=2)
            ins = base + ["-stream_loop", "1", "-i", clip, "-i", wav]
        else:
            vf = f"[0:v]{hold},format=yuv420p[v];" + audio_f.format(a=1); ins = base + ["-i", wav]
        run(FF, "-y", *ins, "-filter_complex", vf, "-map", "[v]", "-map", "[aout]", "-t", f"{d:.3f}", *X264,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", seg)
        segs.append(seg)
        report.append({"slide": k, "start": round(t_total, 2), "seconds": round(d, 2), "speech": round(d - 2 * PAD, 2),
                       "anim_frames": frames[k], "cues": [round(c, 2) for c in cues[k]] if k in cues else ([round(cue8, 2)] if k == 8 else None)})
        print(f"slide {k:2d}: {d:5.1f} s", flush=True); t_total += d
    lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    joined = os.path.join(tmp, "joined.mp4")
    run(FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", joined)
    # thumbnail: the finished title slide, embedded as the file's cover picture
    thumb = os.path.join(tmp, "s01", f"f{frames[1] - 1:04d}.png")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    # the concat leaves the video starting ~20 ms after the audio, which some players show as a black first frame:
    # shift the video so the title is there at 0
    vs = float(subprocess.check_output([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time", "-of", "csv=p=0", joined]).decode())
    run(FF, "-y", "-itsoffset", f"{-vs:.6f}", "-i", joined, "-i", joined, "-i", thumb, "-map", "0:v", "-map", "1:a", "-map", "2", "-c", "copy", "-c:v:1", "png",
        "-disposition:v:1", "attached_pic", "-movflags", "+faststart", a.out)
    total = dur(a.out)
    json.dump({"total_seconds": round(total, 2), "slides": report}, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"wrote {a.out}: {total:.1f} s ({int(total // 60)}:{total % 60:04.1f})" + ("  OVER 5:00" if total > 300 else ""))

if __name__ == "__main__":
    main()
