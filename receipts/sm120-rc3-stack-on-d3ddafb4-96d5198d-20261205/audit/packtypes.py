# Lists GGUF tensor names/types/shapes in a .basalt pack's `gguf` section (read-only). Internal run diff audit.
import sys, struct, collections
sys.path.insert(0, sys.argv[2]); from model_file import ModelFile
m = ModelFile(sys.argv[1]); print("sections", m.names())
off, size = m.section("gguf") if "gguf" in m.names() else m.section(m.names()[0])
f = open(sys.argv[1], "rb"); f.seek(off)
def rd(fmt): return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]
def rs(): n = rd("Q"); return f.read(n).decode("utf-8", "replace")
assert f.read(4) == b"GGUF", "no gguf"; ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def skip(t):
    if t == 8: rs()
    elif t == 9:
        it = rd("I"); n = rd("Q")
        for _ in range(n): skip(it)
    else: f.read(SZ[t])
kv = {}
for _ in range(nkv):
    k = rs(); t = rd("I")
    if t in (4,5,10) and ("embedding_length" in k or "block_count" in k or "head_count" in k or "key_length" in k): kv[k] = rd({4:"I",5:"i",10:"Q"}[t])
    else: skip(t)
print(kv)
cnt = collections.Counter()
for _ in range(nt):
    name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; t = rd("I"); rd("Q")
    if ".blk." in name or name.startswith("blk."):
        parts = name.split("."); i = parts.index("blk") if "blk" in parts else 0; key = ".".join(parts[i+2:])
    else: key = name
    cnt[(key, t, tuple(dims))] += 1
for (k, t, d), n in sorted(cnt.items()): print(f"{n:4d} type={t:3d} dims={list(d)} {k}")
