"""Internal run Arm B: dec_moe_parity --a3b on RTX 5060 Ti box (GPU 0 only).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json, re, subprocess, sys
tag = sys.argv[1]
TEST = "/cas106/45ce062d72d5b4beeff8b885a75564fd5ddcadf3e9e907e65f306c38bf8abec3/dec_moe_parity"
p = subprocess.run([TEST, "--a3b"], capture_output=True, text=True)
open(f"logs/{tag}.out", "w").write(p.stdout)
open(f"logs/{tag}.err", "w").write(p.stderr)
lines = p.stdout.splitlines()
eq = [l for l in lines if "bitwise equal (" in l]
bad = [l for l in lines if re.search(r"differ", l) and "bitwise equal (0 of" not in l]
widths = sorted({int(m) for l in eq for m in re.findall(r"T=(\d+)", l)})
ok = p.returncode == 0 and "all bitwise equal" in p.stdout and not bad and len(eq) == 90 and widths == [1, 3, 8, 9, 12, 16]
print(json.dumps(dict(
    authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"],
    test=TEST,
    rc=p.returncode,
    checks_equal=len(eq),
    checks_bad=bad,
    widths=widths,
    all_bitwise_equal=ok,
    staged_checks=[l.strip() for l in eq if "staged" in l],
)))
sys.exit(0 if ok else 1)
