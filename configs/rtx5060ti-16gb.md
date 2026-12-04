# RTX 5060 Ti 16 GB, 128K input

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

Build Basalt revision `9e73848824f1dee1f1fdd4bbc0feed39036e488d` for CUDA architecture 120 with `BASALT_MODELS=qwen4exp`. Convert the RadixArk NVFP4 checkpoint with `tools/convert/convert.py --checkpoint "$CHECKPOINT" --out "$PACK" --workers 6`. The tested pack contains 16 sections, including the MTP tensors. This recipe runs plain greedy decode.

Set `BASALT` to the built executable and `PACK` to the pack's absolute path. From the recipe repository root, start the native engine with Python 3.11 or later.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 BASALT PACK
python3 - <<'PY'
import os
import pathlib
import tomllib

path = pathlib.Path("configs/rtx5060ti-16gb.toml").resolve()
with path.open("rb") as f:
    recipe = tomllib.load(f)
binary = os.environ["BASALT"]
profile = str(path.parent / recipe["expert_profile"])
os.execv(binary, [binary, "--model", os.environ["PACK"], "--expert-profile", profile, *recipe["engine_args"]])
PY
```

The packaged profile is a deterministic layer-major enumeration of all 40 × 256 expert slots. The 131,096-token capacity reserves space for the 131,072-token input and generation. The engine keeps KV on the GPU, holds 5,700 expert slots there, and uses four CPU expert workers. The validation used a read-only container with GPU 0 as its only exposed GPU, a 15 GiB container RAM limit, and the pack on a separate writable storage volume.

Both cold launches emitted the same 16 greedy token IDs for the long-context fixture. See the [capacity and decode receipt](../receipts/rtx5060ti-128k-20261204/receipt.json).
