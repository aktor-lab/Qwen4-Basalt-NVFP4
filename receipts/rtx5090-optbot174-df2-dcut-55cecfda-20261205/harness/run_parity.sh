#!/usr/bin/env bash
set -o pipefail
cd <work>/qwen4-work/item218-dcut-55cecfda && python3 -u harness/fast_gate.py --candidate 55cecfda43f8a0f0d974c9a42e3cac5db20a7827-dcut --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first --timeout 2400 --parity-cmd-spec0 "python3 -u harness/parity-15f49c.py spec0" --parity-cmd-spec8 "python3 -u harness/parity-15f49c.py spec8" --out parity/gate_pass.json
