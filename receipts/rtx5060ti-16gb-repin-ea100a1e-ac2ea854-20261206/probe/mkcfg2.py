"""Internal run follow-up: engine argv = the shipped tools/start.sh --tier 16gb command (dry-run), --max-running 8, no
--deterministic-parity, as native --serve wire (logprobs). Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, pathlib, shlex, subprocess, os
out = pathlib.Path("cfg"); out.mkdir(exist_ok=True)
for p, prof in (("A", "/work/prof/2a49b086.prof"), ("B", "/work/prof/ac2ea854.prof")):
    for mode in ("dflash2", "mtp"):
        cmd = ["bash", "start16.sh", "--tier", "16gb", "--model", "/pack/Qwen4-35B-A3B-NVFP4.basalt", "--pack-kind", "bundled",
               "--basalt-bin", "/cas/basalt", "--profile", prof, "--mode", mode, "--max-running", "8", "--dry-run"]
        if mode == "dflash2":
            cmd += ["--dflash2", "/dflash2"]
        line = subprocess.run(cmd, capture_output=True, text=True, check=True, env=dict(os.environ, QWEN4_HOST_MEM_KIB="32676996")).stdout.strip()
        a = shlex.split(line)[2:]          # drop the two env assignments
        assert a[1] == "serve"
        i = a.index("--host"); del a[i:i + 4]   # --host H --port P (native wire has no HTTP listener)
        a[1] = "--serve"
        name = f"{p}-{'df2' if mode == 'dflash2' else 'mtp'}-def"
        (out / f"{name}.json").write_text(json.dumps({"args": a, "lp": 5, "new": 64, "start_sh": line}))
        print(name, " ".join(a))
