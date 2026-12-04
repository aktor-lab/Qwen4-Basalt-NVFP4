"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
"""One admitted cold engine session. Keep the token wire and the NVML samples."""
import argparse, json, os, signal, subprocess, sys, threading, time
from pathlib import Path

p=argparse.ArgumentParser()
for k in ('binary','out','kind'): p.add_argument('--'+k,required=True)
for k,d in [('slots',10240),('spec',8),('ctx',8448),('width',0)]: p.add_argument('--'+k,type=int,default=d)
a=p.parse_args()
r=Path(os.getenv('LOCAL_AI_SHARED','/path/to/qwen4-basalt'))
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)

cmd=[a.binary,'--serve','--model',os.getenv('QWEN4_MODEL','/path/to/Qwen4-35B-A3B-NVFP4.basalt'),'--spec',str(a.spec),'--max-context',str(a.ctx),'--kv',os.getenv('KV','fp16'),'--ple-io',os.getenv('PLE','ram'),'--expert-cache',str(a.slots),'--expert-profile',os.getenv('QWEN4_EXPERT_PROFILE','/path/to/qwen4exp-40x256.prof'),'--resident-experts' if a.slots==10240 else '--mmap-experts','--adapt-swaps','0','--peer-adapt-swaps','0','--prompt-cache','0','--ram-reserve-mib','4096','--vram-reserve-mib','1024','--pool-workers','4','--prefill-cpu-share','0']
if a.width: cmd+=['--dflash2',os.getenv('QWEN4_DFLASH2','/path/to/RadixArk--Qwen4-35B-A3B-Dflash2'),'--exp',f"df2_max_t={a.width}"+(","+os.environ["EXTRA_EXP"] if os.getenv("EXTRA_EXP") else "")]
cmd+=['--max-running',os.getenv('MR','8'),'--checkpoint-pool-mib','0','--eos-ids','2147483647']
if os.getenv('LANE2_DETERMINISTIC')=='1': cmd+=['--deterministic-parity']
(out/'cmd.json').write_text(json.dumps(cmd))
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(out/'engine.log').open('w'),bufsize=1,text=True)
monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.limit','--format=csv,noheader,nounits','-lms','40'],stdout=(out/'board.csv').open('w'))
wire=(out/'wire.log').open('w',buffering=1)
def line():
    s=proc.stdout.readline()
    if not s: raise RuntimeError(f'engine exit {proc.poll()}')
    wire.write(s)
    if s.startswith(('ERR','BWAIT')): raise RuntimeError(s)
    return s.strip().split()
def send(s): proc.stdin.write(s+'\n'); proc.stdin.flush()
def fixture(name):
    path=Path('fixtures')/(name+'.ids')
    return path.read_text().strip()
def solo(name):
    send(f'GEN 128 temperature=0 seed=42 {fixture(name)}')
    ids=[]
    while True:
        t=line()
        if t[:1]==['T']: ids+=list(map(int,t[1:]))
        if t[:1]==['DONE']:
            assert len(ids)==int(t[1]) and ids,t
            return dict(ids=ids,done=t,rate=len(ids)*1000/float(t[4]))
def batch(names):
    for i,name in enumerate(names):
        hold=' more=1' if i<3 else ''
        send(f'BGEN {i} 128 temperature=0 seed=42{hold} {fixture(name)}')
    rows={name:dict(ids=[]) for name in names}
    finished=set(); first=[]
    while len(finished)<4:
        t=line()
        if t[:1]==['T']: first.extend(map(int,t[1:]))
        if t[:1]==['BADM']:
            rows[names[int(t[1])]]['ids'].extend(first)
            first=[]
        if t[:1]==['BT']: rows[names[int(t[1])]]['ids']+=list(map(int,t[2:]))
        if t[:1]==['BDONE']:
            index=int(t[1]); finished.add(index); rows[names[index]]['done']=t
            assert len(rows[names[index]]['ids'])==int(t[2]) and int(t[2])>0,t
    return rows
try:
    while line()[:1]!=['READY']: pass
    if f'expert cache {a.slots} slots,' not in (out/'engine.log').read_text(): raise ValueError('unexpected cache residency')
    names=['conv','struct','prose','code']
    rows={}
    if a.kind=='batch': rows=batch(names)
    else:
        cases={'short':names,'gate':['8192-prose'],'deep':[f'{a.ctx-256}-{n}' for n in ('code','prose','structured')]}[a.kind]
        for name in cases:
            start=time.monotonic(); rows[name]=solo(name); rows[name]['elapsed_s']=time.monotonic()-start
            if a.kind=='gate' and rows[name]['elapsed_s']>30: raise TimeoutError('ready-engine fast gate exceeded 30 seconds')
    (out/'rows.json').write_text(json.dumps(rows))
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    monitor.terminate(); monitor.wait()
