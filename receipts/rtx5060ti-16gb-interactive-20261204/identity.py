"""Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json,pathlib,sys
import greedy_identity as gi
tag,engine,slots,spec,det,workers,swaps=sys.argv[1:]
model='/data/models/Qwen4-35B-A3B-NVFP4.basalt'
extra=['--gpu','0','--spec',spec,'--kv','int8','--max-running','1','--max-context','8192','--ple-io','direct','--ram-reserve-mib','6144','--prompt-cache','0','--mmap-experts','--kv-resident','0','--vram-reserve-mib','1024','--checkpoint-pool-mib','0','--expert-cache',slots,'--pool-workers',workers,'--adapt-swaps',swaps,'--peer-adapt-swaps','0','--prefill-cpu-share','0','--expert-profile','/data/profile.bin']
if det=='1':extra.append('--deterministic-parity')
args=gi.build_args(model,extra)
fixtures=pathlib.Path('/data/source/data/bench')
prompts=[(fixtures/(name+'.ids')).read_text().strip() for name in gi.PROMPTS]
out=gi.run(tag,engine,args,prompts,128,pathlib.Path('logs'))
if out is None:raise SystemExit(2)
print(json.dumps(dict(authors=['Lasse (Maxrio9)','Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],args=args,engine=engine,fixtures=gi.PROMPTS,output_ids=out)))
