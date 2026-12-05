"""Internal run shared settings: GB10 DGX Spark #6 (sm_121a) cross-arch gate for RC2 + auto dflash2-nvfp4 default.

A = RC2 6278d542 (CAS 717907b3, built on DGX Spark #4), B = private lab engine d3ddafb4 (RC2 + auto dflash2-nvfp4 default
for one-card servers whose pack bundles a DFlash 2 section). Pack: bundled-DF2 jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e.
Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.
"""
from pathlib import Path

I = Path.home() / "qwen4-work/run"
SRC = I / "src"                       # d3ddafb4 source tree (serve/, data/); serve/ is identical to 6278d542's
BINS = {"A": I / "bin/a/basalt", "B": I / "bin/b/basalt"}
COMMITS = {"A": "6278d542", "B": "d3ddafb4"}
PACK = str(I / "packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
FIXTURES = I / "fixtures"
MEMGUARD = str(Path.home() / ".local/bin/memguard.sh")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"   # the GB10 knobs internal run used, same for every arm/leg

# --answer-room is a serve.server option (ABBA passes --answer-room 0 there); the raw wire has none.
# Engine flags common to parity legs and ABBA servers. No --drafter / --dflash2 / --spec: each build runs its own default.
COMMON = ["--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
          "--max-running", "8", "--max-context", "8848", "--expert-cache", "10240", "--expert-profile", PROFILE,
          "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0", "--exp", EXP]
