"""Launch serve.server while capturing native engine DONE/BDONE telemetry lines."""
import runpy
import sys
import time
from pathlib import Path

src, engine, wire_path, *args = sys.argv[1:]
sys.path.insert(0, src); sys.path.insert(0, src + "/tools")
from serve.engine import process

orig_line = process.engine_line
wire = Path(wire_path).open("w", buffering=1)

def capture(line):
    line = orig_line(line)
    if line.startswith(("DONE ", "BDONE ", "BADM ", "BSOLO ")):
        wire.write(f"{time.monotonic_ns()} {line}")
    return line

process.engine_line = capture
sys.argv = ["serve.server", "--engine-bin", engine, *args]
runpy.run_module("serve.server", run_name="__main__")
