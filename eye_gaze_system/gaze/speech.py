"""Read a phrase aloud with the operating system's own speech engine (no extra packages).

Batch 2 (message mapping + text-to-speech) can replace `say` with their module.
"""

from __future__ import annotations

import shutil
import subprocess
import sys


def say(text: str) -> None:
    """Start speaking in the background; silently does nothing if no engine is available."""
    if not text.strip():
        return
    if sys.platform == "win32":
        quoted = text.replace("'", "''")  # double single quotes inside a PowerShell string literal
        cmd = ["powershell", "-NoProfile", "-Command",
               "Add-Type -AssemblyName System.Speech; "
               f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{quoted}')"]
    elif sys.platform == "darwin":
        cmd = ["say", text]
    else:
        engine = next((e for e in ("spd-say", "espeak-ng", "espeak") if shutil.which(e)), None)
        if engine is None:
            return
        cmd = [engine, text]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass
