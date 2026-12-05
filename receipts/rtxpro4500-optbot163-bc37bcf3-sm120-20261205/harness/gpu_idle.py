"""Internal run GPU idle check: ignore desktop Chromium/Electron --type=gpu-process clients (Brave, Orca IDE),
which nvidia-smi lists as compute apps on this desktop card; any other compute app still blocks.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import subprocess, time
from pathlib import Path


def _blocking() -> list[str]:
    out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    bad = []
    for pid in (p.strip() for p in out.splitlines() if p.strip()):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "--type=gpu-process" in cmd:
            continue
        bad.append(f"{pid}:{cmd[:80]}")
    return bad


def wait_gpu_idle(timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        b = _blocking()
        if not b:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 still busy: {b}")
