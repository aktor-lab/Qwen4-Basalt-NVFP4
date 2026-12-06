"""Internal run per-card configuration (RC3 sm_120 stack rebased on public d3ddafb4 + d72817f5).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Arms (all built in nvidia/cuda:13.0.2-devel-ubuntu24.04 on RTX PRO 4500 box CCD1: CUDA 13.0.88, GCC 13.3, glibc 2.39):
  P = public d3ddafb4                       (speed control; token-match reference "vs plain d3ddafb4", information only)
  C = d3ddafb4 + d72817f5 (lab ctl-d3ddafb4-d72817f5 @ d2d4f1ff)   (exact-parity control)
  H = new head 96d5198d (lab rc3-sm120-on-d3ddafb4 = d3ddafb4 + 11 RC3 picks + d72817f5)

Card is chosen by CARD=pro6000|5090. README setup: bundled-DF2 pack 85d2c8607e, expert profile 2a49b086,
tools/start.sh tier flags (96gb on the PRO 6000, 32gb-5090 on the RTX 5090), stock clocks.
"""
import json
import os
from pathlib import Path

CARD = os.environ.get("CARD", "")
COMMITS = {
    "P": "d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c",
    "C": "d2d4f1ffca298ffbb9ecb0f4a0faa905fce0193f",
    "H": "96d5198dce32ed8c315bca29c5dfb467d818a5bc",
}
PACK_SHA256 = "40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9"
PACK_BYTES = 46176601478
PROFILE_SHA256 = "2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a"

if CARD == "pro6000":
    ROOT = Path("/scratch/work/rc3-sm120-on-d3ddafb4-pro6000-run3")
    PACK = "/scratch/models/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt"
    DF2_DIR = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
    PY = "/scratch/work/official1263-venv/bin/python"
    TIER = "96gb"
    CARD_NAME = "rtxpro6000"
    GPU_KEY = "RTX PRO 6000 box"
    # README 96gb tier engine flags (tools/start.sh, --ple-io auto -> ram on this 122 GiB host). Parity uses one --exp for every
    # mode: the README DF2 exp with df2_max_t=40 instead of 8, so DF2 keeps drafting at 8 slots and the c=8 bgen8 probe
    # exercises the verify path (with the README df2_max_t=8, c=8 DF2 stands down to plain decode).
    TIER_FLAGS = ["--gpu", "0", "--kv", "int8", "--ple-io", "ram", "--resident-experts", "--expert-cache", "10240",
                  "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0"]
    PARITY_EXP = "a3b_down_stream_min=65,df2_max_t=40,q80p_2048=0"
elif CARD == "5090":
    ROOT = Path.home() / "qwen4-work/rc3-sm120-on-d3ddafb4-5090"
    PACK = str(Path.home() / "qwen4-work/community1/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")
    DF2_DIR = str(Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
    PY = str(Path.home() / "runs/basalt5090/py/bin/python")
    TIER = "32gb-5090"
    CARD_NAME = "rtx5090"
    GPU_KEY = "RTX 5090 box"
    # README 32gb-5090 tier engine flags (--ple-io auto -> ram on this 91 GiB host); README DF2 exp at 8K (df2_max_t=40 already).
    TIER_FLAGS = ["--gpu", "0", "--kv", "int8", "--ple-io", "ram", "--resident-experts", "--prompt-cache", "0"]
    PARITY_EXP = "df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
else:
    raise SystemExit("set CARD=pro6000|5090")

H = ROOT / "harness"
ORIG = Path("/scratch/work/rc3-sm120-on-d3ddafb4-pro6000")  # run3: binaries, profile, fixtures and GPU lock stay at the run-1 paths
PROFILE = str(ORIG / "qwen4exp-40x256.prof")
FIXTURES = ORIG / "fixtures"
LOCK = ORIG / "gpu.lock"


def bins():
    """arm -> engine binary inside its install tree (inst/<arm>/bin/basalt, a byte copy of the CAS binary, so that
    `basalt serve` runs the serve/ Python of the same commit)."""
    return {a: str(ORIG / "inst" / a / "bin" / "basalt") for a in COMMITS}


def cas():
    return json.loads((ROOT / "bins.json").read_text())
