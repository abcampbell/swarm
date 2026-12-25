"""Additional model sweeps. Separate output from the unchanged reference harness."""
from pathlib import Path
import argparse, csv, datetime, hashlib, json, os, platform, socket, subprocess, sys, time, uuid
from types import SimpleNamespace

import run as reference
from fleet import publish, total_memory

SCHEMA = 'swarm-capacity-1'
HERE = Path(__file__).resolve().parent
LEVELS = {'S':(256,4,4),'M':(512,8,8),'L':(768,12,12),'XL':(1024,24,16)}
FIELDS = ('run_id hostname utc system profile kind level artifact sha256 backend build threads precision '
          'parameters batch sequence seconds prompt_tps generation_tps training_tps peak_allocated_bytes '
          'examples_per_second ram_copy_gib_s storage_write_mib_s storage_read_mib_s status error').split()


def worker(level, seconds, device):
    import torch
    from train_bench import GPT, pick_device, sync
    d = pick_device(device)
    if d == 'cuda':
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1337)
    threads = reference.physical_cores()
    torch.set_num_threads(threads)
    dim, layers, heads = LEVELS[level]
    batch, seq, vocab = 2, 256, 8192
    model = GPT(vocab, seq, dim, layers, heads).to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    data = torch.randint(vocab, (8,batch,seq+1)).to(d)
    def step(i):
        x = data[i % len(data)]
        out = model(x[:,:-1])
        loss = torch.nn.functional.cross_entropy(out.flatten(0,1), x[:,1:].flatten())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach()
    for i in range(3):
        step(i)
    sync(d)
    start = time.perf_counter()
    steps = 0
    while True:
        loss = step(steps)
        steps += 1
        sync(d)
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            break
    if not torch.isfinite(loss).item():
        raise ArithmeticError("nonfinite loss")
    row = dict(backend=d, build=str(torch.__version__), precision='fp32', threads=threads,
               parameters=sum(p.numel() for p in model.parameters()), batch=batch, sequence=seq,
               seconds=round(elapsed,3), training_tps=round(steps*batch*seq/elapsed,2))
    if d == 'cuda':
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   accelerator=torch.cuda.get_device_name(0))
    print(json.dumps(row))


def inference(a, path, row):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    row['sha256'] = h.hexdigest()
    threads = reference.physical_cores()
    args = SimpleNamespace(llama_bench=a.llama_bench,model=str(path),n_prompt=512,n_gen=128,reps=5)
    if a.backend == 'cpu':
        extra = ['-ngl','0','-dev','none','-t',str(threads)]
    else:
        devices = reference.output([a.llama_bench,'--list-devices'])
        if not any(s in devices for s in ('CUDA','Metal','MTL','Vulkan','ROCm','SYCL')):
            raise RuntimeError('No supported accelerator reported')
        extra = ['-ngl','99']
        row['devices'] = devices
    pp, tg, raw = reference.llama(args, extra)
    row.update(prompt_tps=pp,generation_tps=tg,raw=raw,build=raw[0].get('build_commit',''),
               threads=raw[0].get('n_threads',''),backend=raw[0].get('backends',a.backend))


def aggregate(folder, target):
    seen = set()
    with target.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for path in sorted([*folder.glob('*.json'), *folder.glob('*/*.json')]):
            try:
                if path.stat().st_size > 8*1024**2:
                    continue
                obj = json.loads(path.read_bytes())
                if obj.get('schema') != SCHEMA or obj['run_id'] in seen:
                    continue
                uuid.UUID(obj['run_id'])
                for item in obj['rows']:
                    data = {k:item.get(k,'') for k in FIELDS}
                    for k in ('run_id','hostname','utc','system','profile'):
                        data[k] = obj[k]
                    for k,v in data.items():
                        if isinstance(v,str) and v.lstrip().startswith(('=', '+','-','@')):
                            data[k] = "'" + v
                    writer.writerow(data)
                seen.add(obj['run_id'])
            except (ValueError,KeyError,TypeError,AttributeError,OSError) as e:
                print(f"Skipping {path.name}: {e}", file=sys.stderr)
    print(f"{len(seen)} reports in {target}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',action='append',default=[],metavar='LEVEL=FILE')
    p.add_argument('--backend',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--llama-bench',default='llama-bench')
    p.add_argument('--train-through',choices=LEVELS)
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--local',type=Path,default=Path.home()/'swarm-capacity')
    p.add_argument('--drop',type=Path)
    p.add_argument('--collect',type=Path)
    p.add_argument('--csv',type=Path,default=Path('capacity.csv'))
    p.add_argument('--worker',choices=LEVELS,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        worker(a.worker,60,a.device)
        return 0
    if a.collect:
        aggregate(a.collect,a.csv)
        return 0
    if not (a.model or a.train_through):
        p.error("Supply --model LEVEL=FILE or --train-through")
    a.local.mkdir(parents=True,exist_ok=True)
    out=dict(schema=SCHEMA,run_id=uuid.uuid4().hex,hostname=socket.gethostname(),
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
             system=platform.platform(),profile='native-v1',rows=[])
    dest=a.local/(out['run_id']+'.json')
    def record(row):
        out['rows'].append(row)
        partial=dest.with_suffix('.part')
        partial.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
        partial.replace(dest)
        print(json.dumps({k:v for k,v in row.items() if k!='raw'}),flush=True)
    for spec in a.model:
        level,sep,file=spec.partition('=')
        if not sep or not level or not file:
            p.error('Each model needs LEVEL=FILE')
        path=Path(file)
        row=dict(kind='inference',level=level,artifact=path.name,backend=a.backend,status='ok')
        try:
            inference(a,path,row)
        except Exception as exc:
            row.update(status='failed',error=str(exc))
        record(row)
    if a.train_through:
        mem=total_memory()
        for level in LEVELS:
            row=dict(kind='training',level=level,artifact='synthetic GPT',status='ok')
            try:
                if mem is not None and mem < 12*2**30:
                    raise MemoryError('Training skipped below 12 GiB RAM')
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',level,'--device',a.device],
                                    capture_output=True,text=True,timeout=900)
                if proc.returncode:
                    raise RuntimeError(f"worker exit {proc.returncode} {proc.stderr[-600:]}")
                row.update(json.loads(proc.stdout.strip().splitlines()[-1]))
            except Exception as exc:
                row.update(status='failed',error=str(exc))
            record(row)
            if level==a.train_through or row['status']!='ok':
                break
    print(dest)
    if a.drop:
        publish(dest,a.drop)
    return int(any(r["status"]!="ok" for r in out["rows"]))


if __name__ == "__main__":
    sys.exit(main())
