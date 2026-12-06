"""Internal run: engine argv per (profile, mode, det) for RTX 5060 Ti box, exactly the earlier run's shipped 16 GB DFlash2 8K config.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, pathlib
PROFILES = {"A": "/work/prof/2a49b086.prof", "B": "/work/prof/ac2ea854.prof"}
EXP = "a3b_down_stream_min=65,df2_max_t=8"
out = pathlib.Path("cfg"); out.mkdir(exist_ok=True)
for p, path in PROFILES.items():
    for mode in ("df2", "spec0"):
        for det in (0, 1):
            for lp in (5, 0):
                a = ["/cas/basalt", "--serve", "--gpu", "0", "--model", "/pack/Qwen4-35B-A3B-NVFP4.basalt",
                     "--spec", "0" if mode == "spec0" else "8", "--kv", "int8", "--max-running", "8", "--max-context", "8704",
                     "--ple-io", "direct", "--ram-reserve-mib", "6144", "--prompt-cache", "0", "--mmap-experts",
                     "--kv-resident", "0", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0", "--expert-cache", "5600",
                     "--pool-workers", "8", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prefill-cpu-share", "0",
                     "--suffix-draft", "0", "--expert-profile", path]
                if mode == "df2":
                    a += ["--dflash2", "/dflash2"]
                a += ["--exp", EXP]
                if det:
                    a += ["--deterministic-parity"]
                name = f"{p}-{mode}-d{det}" + ("" if lp else "-nolp")
                (out / f"{name}.json").write_text(json.dumps({"args": a, "lp": lp, "new": 64}))
