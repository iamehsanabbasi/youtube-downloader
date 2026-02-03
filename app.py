import os
import re
import subprocess
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import streamlit as st

# ---------------- Helpers ----------------
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def newest_file(out_dir: Path, ext: str) -> Path | None:
    files = sorted(
        out_dir.glob(f"*.{ext}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    return files[0] if files else None


def write_txt(path: Path, text: str):
    path.write_text(text, encoding="utf-8", errors="replace")


def vtt_to_text(vtt: str) -> str:
    out_lines = []
    prev = None
    for raw in vtt.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("WEBVTT"):
            continue
        if "-->" in line:
            continue
        if line.isdigit():
            continue
        line = re.sub(r"<[^>]+>", "", line).strip()
        if not line:
            continue
        if line == prev:
            continue
        out_lines.append(line)
        prev = line
    return "\n".join(out_lines).strip() + "\n"


def run_cmd_with_progress(
    cmd: List[str],
    *,
    cwd: Optional[Path] = None,
    phase_label: str = "",
) -> Tuple[int, str]:
    env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH','')}"}

    progress = st.progress(0)
    status = st.empty()

    last_lines: Deque[str] = deque(maxlen=200)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=env,
    )

    pct_seen = False

    def update_ui(line: str):
        nonlocal pct_seen
        s = line.rstrip("\n")
        if not s:
            return

        last_lines.append(s)

        m = PCT_RE.search(s)
        if m:
            try:
                pct = float(m.group(1))
                pct = max(0.0, min(100.0, pct))
                pct_seen = True
                progress.progress(int(round(pct)))
            except Exception:
                pass

        status.info(f"{phase_label}…")

    assert proc.stdout is not None
    for line in proc.stdout:
        update_ui(line)

    proc.wait()
    code = proc.returncode

    if not pct_seen:
        progress.progress(100 if code == 0 else 0)
    elif code == 0:
        progress.progress(100)

    return code, "\n".join(last_lines)


# ---------------- UI ----------------
st.set_page_config(page_title="YouTube → mp3/mp4 (+ Transcription)", layout="centered")
st.title("YouTube downloader + transcription")

url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

output_format = st.selectbox("Output format", ["mp3", "mp4"], index=0)

st.subheader("Output location")
base_dir = st.text_input("Base output folder", value=str(Path.home() / "yt-research"))
subdir = st.text_input("Project / subfolder (optional)", value="")

prefer_captions = st.checkbox(
    "Prefer YouTube captions if available (recommended for trailers)",
    value=True
)

# ---- Transcription controls ----
transcribe = st.checkbox("Also transcribe with Whisper", value=True)

enhance_speech = st.checkbox(
    "Enhance speech before Whisper (recommended for trailers)",
    value=True,
    disabled=not transcribe,   # ✅ UI disabled
    help="Only applies when transcription is enabled."
)

if output_format == "mp4" and transcribe:
    st.info("Transcription is available for mp3 output only.")

default_model = "/Users/ehanabbasi/dev/whisper-models/ggml-medium.bin"
model_path = st.text_input(
    "Whisper model path",
    value=default_model,
    disabled=not transcribe or output_format != "mp3"
)

run = st.button("Run", type="primary", disabled=not url.strip())


# ---------------- Run pipeline ----------------
if run:
    out_dir = Path(base_dir).expanduser().resolve()
    if subdir.strip():
        out_dir = out_dir / subdir.strip()
    ensure_dir(out_dir)

    st.info(f"Output folder: {out_dir}")

    # ---- Download ----
    st.subheader("1️⃣ Downloading")

    outtmpl = str(out_dir / "%(title)s.%(ext)s")

    if output_format == "mp3":
        cmd = [
            "yt-dlp", "--newline",
            "-x", "--audio-format", "mp3",
            "-o", outtmpl,
            "--force-overwrites",
            url.strip(),
        ]
    else:
        cmd = [
            "yt-dlp", "--newline",
            "-f", "mp4",
            "-o", outtmpl,
            "--force-overwrites",
            url.strip(),
        ]

    code, _ = run_cmd_with_progress(cmd, phase_label="Downloading", cwd=out_dir)
    if code != 0:
        st.error("Download failed.")
        st.stop()

    file_path = newest_file(out_dir, output_format)
    if not file_path:
        st.error("No output file found.")
        st.stop()

    st.success(f"File ready: {file_path.name}")

    # ---- Captions ----
    if prefer_captions:
        st.subheader("2️⃣ Captions")

        vtt_before = {p.name for p in out_dir.glob("*.vtt")}

        subs_cmd = [
            "yt-dlp", "--newline",
            "--skip-download",
            "--write-subs", "--write-auto-subs",
            "--sub-langs", "en.*",
            "--sub-format", "vtt",
            "-o", str(out_dir / "%(title)s.%(ext)s"),
            "--force-overwrites",
            url.strip(),
        ]

        code, _ = run_cmd_with_progress(subs_cmd, phase_label="Fetching captions", cwd=out_dir)
        if code == 0:
            new_vtts = [p for p in out_dir.glob("*.vtt") if p.name not in vtt_before]
            if new_vtts:
                vtt = max(new_vtts, key=lambda p: p.stat().st_mtime)
                captions_txt = file_path.with_suffix(".captions.txt")
                write_txt(captions_txt, vtt_to_text(vtt.read_text(errors="replace")))
                for p in new_vtts:
                    try:
                        p.unlink()
                    except Exception:
                        pass
                st.success(f"Captions saved: {captions_txt.name}")

    # ---- Whisper ----
    if transcribe and output_format == "mp3":
        st.subheader("3️⃣ Whisper transcription")

        model = Path(model_path).expanduser()
        if not model.exists():
            st.error("Whisper model not found.")
            st.stop()

        input_audio = file_path
        temp_wav = None

        # ✅ Logic guard: only run if both enabled
        if enhance_speech and transcribe:
            temp_wav = file_path.with_name(f"{file_path.stem}__speech.wav")
            af = (
                "highpass=f=80,lowpass=f=8000,"
                "afftdn,dynaudnorm,"
                "acompressor=threshold=-18dB:ratio=3"
            )

            ff_cmd = [
                "ffmpeg", "-y",
                "-i", str(file_path),
                "-vn", "-ac", "1", "-ar", "16000",
                "-af", af,
                str(temp_wav),
            ]

            code, _ = run_cmd_with_progress(ff_cmd, phase_label="Enhancing audio", cwd=out_dir)
            if code == 0 and temp_wav.exists():
                input_audio = temp_wav

        out_base = file_path.with_suffix("")
        whisper_cmd = [
            "whisper-cli",
            "-m", str(model),
            "-f", str(input_audio),
            "-nt", "-otxt", "-pp",
            "-of", str(out_base),
            "-nth", "0.90",
        ]

        code, _ = run_cmd_with_progress(whisper_cmd, phase_label="Transcribing", cwd=out_dir)
        if code != 0:
            st.error("Whisper failed.")
            st.stop()

        transcript = file_path.with_suffix(".txt")
        if transcript.exists():
            st.success(f"Transcript created: {transcript.name}")

        if temp_wav and temp_wav.exists():
            try:
                temp_wav.unlink()
            except Exception:
                pass

    st.divider()
    st.success("Done ✅")
