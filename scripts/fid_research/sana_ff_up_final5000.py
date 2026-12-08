"""Conditional ordinary MJHQ5000 comparison of one FID-trained packed SANA FF update."""
import argparse
from contextlib import ExitStack
import ctypes
import fcntl
import gc
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

if __name__=='__main__' and sys.argv[1:2] in (['prepare'],['gate'],['verify']):
    os.environ['CUDA_VISIBLE_DEVICES']=''

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from atomic_metadata import atomic_write_text
import sana_ff_up_final_gate as gatekeeper
from sana_ff_up_final_gate import (ARMS, OUT, PARENT, cap, digest, fit, freeze, gate, prepare, read, rel, require)


def route(arm):
    require(arm in ARMS,'Unknown terminal FF deployment')
    return dict(stock_calls=20 if arm=='stock' else 19,selected_calls=int(arm=='selected'),
                selected_at=[] if arm=='stock' else [20])


class Deployment:
    def __init__(self,plan):
        cap.midpoint.prepare_device()
        self.pipe = fit.public_pipeline()
        self.stock = self.pipe.transformer.transformer_blocks[0]
        self.switch = None
        self.plan = plan

    def activate(self,arm):
        if arm=='selected' and self.switch is None:
            path = PARENT/'selected_up.safetensors'
            require(digest(path)==self.plan['selected_file'],'Changed fitted UP')
            tensors = load_file(str(path),device='cpu')
            require(set(tensors)=={fit.KEY} and cap.tensor_hash(tensors[fit.KEY])==self.plan['selected_words'],
                    'Different physical packed UP')
            self.switch = fit.alternate(self.pipe,tensors[fit.KEY])
            require(self.switch.stock is self.stock and self.switch.alternate.m is not self.stock.m,
                    'Candidate requires two independent native modules')
        self.pipe.transformer.transformer_blocks[0] = self.stock if arm=='stock' else self.switch

    def image(self,arm,row,*,observe):
        module = self.pipe.transformer.transformer_blocks[0]
        require(module is (self.stock if arm=='stock' else self.switch),'Wrong active native deployment')
        calls = []
        if self.switch is not None:
            self.switch.calls = 0
        with ExitStack() as stack:
            if observe:
                for key,part in [('stock',self.stock)]+([('selected',self.switch.alternate)] if arm=='selected' else []):
                    handle = part.register_forward_pre_hook(lambda _m,_args,role=key:calls.append(role))
                    stack.callback(handle.remove)
            image = cap.generate_one(self.pipe,'sana',row,1024,20)
        require(len(self.pipe.scheduler.timesteps)==20 and self.pipe.scheduler.step_index==20 and
                (self.switch is None or self.switch.calls==(20 if arm=='selected' else 0)),
                'Unexpected ordinary denoising step count')
        if observe:
            require(calls==(['stock']*20 if arm=='stock' else ['stock']*19+['selected']),
                    'Observed native routing differs from the frozen schedule')
        return image

    def restore(self):
        self.pipe.transformer.transformer_blocks[0] = self.stock


def selected_probe(live,plan,run):
    """One development re-render checks this actual selected module against its physical kernel replay."""
    selection = read(PARENT/'selection.json')
    rows = read(cap.OUT/'train120.json')
    i = next(i for i,(x,y) in enumerate(zip(selection['pngs'][plan['winner']],selection['pngs']['stock'],strict=True)) if x!=y)
    row = rows[i]
    path = fit.LOCAL/plan['winner']/(row['filename']+'.png')
    require(digest(path)==selection['pngs'][plan['winner']][i],'Changed training replay')
    with Image.open(path) as im:
        expected = cap.rgb_hash(im)
    require(expected!=read(fit.paths(row)[2])['trace']['stock_rgb'],'Probe cannot discriminate stock')
    live.activate('selected')
    require(cap.rgb_hash(live.image('selected',row,observe=True))==expected,'Resident terminal UP differs from its training replay')
    freeze(OUT/'native_probe.json',dict(run=run,id=row['id'],seed=row['seed'],rgb=expected,training_png=digest(path),
           source=rel(path),key=fit.KEY,selected_words=plan['selected_words'],trace=route('selected')))


def image_path(arm,row,*,directory=OUT):
    return directory/'ordinary/images'/arm/(row['filename']+'.png')


def row_receipt(row,arm,run,*,live=None):
    img = image_path(arm,row,directory=OUT)
    path = OUT/'ordinary/rows'/arm/(row['filename']+'.json')
    source = dict(run=run,id=row['id'],seed=row['seed'],arm=arm,embedding=fit.embedding(row),trace=route(arm))
    if not path.exists():
        require(live is not None,'Incomplete ordinary image or row receipt')
        live.activate(arm)
        output = live.image(arm,row,observe=True)
        require(output.mode=='RGB' and output.size==(1024,1024),'Different generated output size')
        img.parent.mkdir(parents=True,exist_ok=True)
        cap.atomic_save_png(output,img)
        freeze(path,dict(**source,png=digest(img)))
    require(read(path)==dict(**source,png=digest(img)),'Unbound final row or PNG')
    return digest(path)


def execution(rows,plan,*,replay):
    from sana_ff_up_final_score import stock_policy
    file = OUT/'execution.json'
    require(not replay or file.is_file(),'Missing final execution')
    choice = stock_policy(rows,plan)
    arms = ['selected'] if choice['reuse'] else list(ARMS)
    embeddings = cap.head.panels.embeddings(rows,encode=False)
    if choice['reuse']:
        original = read(gatekeeper.shared.archived.public.OUT/'execution.json')
        require(embeddings==original['embeddings_sha256'],'Cached conditioning differs from donor')
    freeze(file,dict(protocol=digest(OUT/'protocol.json'),decision=digest(OUT/'decision.json'),choice=choice,
                     arms=arms,embeddings=embeddings,selected_words=plan['selected_words']))
    return choice,arms,digest(file)


def quality(rows,plan,*,replay):
    from sana_ff_up_final_score import evaluate
    choice,arms,run = execution(rows,plan,replay=replay)
    live = None
    row_hashes = {a:[] for a in arms}
    try:
        for i,row in enumerate(rows):
            for arm in (arms if i%2==0 else arms[::-1]):
                marker = OUT/'ordinary/rows'/arm/(row['filename']+'.json')
                if not replay and not marker.exists() and live is None:
                    live = Deployment(plan)
                    selected_probe(live,plan,run)
                row_hashes[arm].append(row_receipt(row,arm,run,live=live))
            if not replay:
                print(f'Ordinary final row {i+1}/{len(rows)} committed or verified',flush=True)
    finally:
        if live is not None:
            live.restore()
            del live
            gc.collect()
            torch.cuda.empty_cache()
    probe = read(OUT/'native_probe.json')
    require(probe['run']==run and probe['trace']==route('selected') and probe['selected_words']==plan['selected_words']
            and probe['training_png']==digest(gatekeeper.ROOT/probe['source']),'Changed native dispatch probe')
    stems = {r['filename'] for r in rows}
    for arm in arms:
        require({p.stem for p in (OUT/'ordinary/rows'/arm).glob('*.json')}==stems==
                {p.stem for p in (OUT/'ordinary/images'/arm).glob('*.png')},'Wrong final ordinary inventory')
    receipt = OUT/'ordinary/completion.json'
    require(not replay or receipt.is_file(),'Missing ordinary completion')
    freeze(receipt,dict(run=run,n=len(rows),arms=arms,ordered_receipts={k:cap.objhash(v) for k,v in row_hashes.items()},
                        native_probe=digest(OUT/'native_probe.json'),scope=plan['native_scope']))
    return evaluate(rows,plan,choice,run,replay=replay)


class DeviceMemory:
    """Independent peak counters for PyTorch and Nunchaku's cudaMallocAsync default pool."""
    def __init__(self):
        self.rt = ctypes.CDLL('libcudart.so.12')
        self.pool = ctypes.c_void_p()
        self.check(self.rt.cudaDeviceGetMemPool(ctypes.byref(self.pool),torch.cuda.current_device()))
        # NVML accounts for device-resident memory beyond the two allocators.
        # Sample only during the first two untimed warmups (one per arm).
        self.nv = ctypes.CDLL('libnvidia-ml.so.1')
        self.check(self.nv.nvmlInit_v2())
        self.handle = ctypes.c_void_p()
        bus_id = ctypes.create_string_buffer(32)
        self.check(self.rt.cudaDeviceGetPCIBusId(bus_id,len(bus_id),torch.cuda.current_device()))
        self.check(self.nv.nvmlDeviceGetHandleByPciBusId_v2(bus_id,ctypes.byref(self.handle)))
        self.sampled = []
        self.stop = Event()
        self.worker = None

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f'Device memory counter failed ({status})')

    def reset(self,*,sample):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        zero = ctypes.c_uint64(0)
        self.check(self.rt.cudaMemPoolSetAttribute(self.pool,8,ctypes.byref(zero)))
        if sample:
            self.sampled = []
            self.stop.clear()
            self.snapshot()
            self.worker = Thread(target=self.poll,daemon=True)
            self.worker.start()

    def snapshot(self):
        triple = (ctypes.c_ulonglong*3)()
        self.check(self.nv.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(triple)))
        self.sampled.append(int(triple[2]))

    def poll(self):
        while not self.stop.wait(.01):
            self.snapshot()

    def finish(self):
        info = {}
        if self.worker is not None:
            self.stop.set()
            self.worker.join()
            self.worker = None
            self.snapshot()
            info.update(sampled_device_used_peak_bytes=max(self.sampled),nvml_samples=len(self.sampled))
        peak = ctypes.c_uint64()
        self.check(self.rt.cudaMemPoolGetAttribute(self.pool,8,ctypes.byref(peak)))
        return dict(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),native_pool_peak_used_bytes=peak.value,
                    **info)

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join()
        self.check(self.nv.nvmlShutdown())


def clocks(rows,plan,*,replay):
    file = OUT/'latency.json'
    ex = read(OUT/'execution.json')
    quality_sha = digest(OUT/'quality.json')
    first = rows[:13]
    orders = [list(ARMS if i%2==0 else ARMS[::-1]) for i in range(13)]
    roots = dict(quality=quality_sha,run=digest(OUT/'execution.json'),ids=[r['id'] for r in first],orders=orders)
    if not file.is_file():
        require(not replay,'Missing fresh final clock')
        live = Deployment(plan)
        monitor = DeviceMemory()
        warm,measured,mem,rgb = ({a:[] for a in ARMS} for _ in range(4))
        try:
            for i,(row,order) in enumerate(zip(first,orders,strict=True)):
                for arm in order:
                    live.activate(arm)
                    monitor.reset(sample=i==0)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    image = live.image(arm,row,observe=False)
                    torch.cuda.synchronize()
                    (warm if i<3 else measured)[arm].append(time.perf_counter()-start)
                    mem[arm].append(dict(resident_modules=1 if live.switch is None else 2,**monitor.finish()))
                    rgb[arm].append(cap.rgb_hash(image))
                print(f'Interleaved final clock {i+1}/13 completed',flush=True)
        finally:
            monitor.close()
            live.restore()
        medians = {a:float(np.median(measured[a])) for a in ARMS}
        freeze(file,dict(**roots,warmup_seconds=warm,measured_seconds=measured,median_seconds=medians,
                         ratio=medians['selected']/medians['stock'],memory=mem,rgb=rgb))
    raw = read(file)
    require(all(raw[k]==v for k,v in roots.items()),'Unbound final clocks')
    for arm in ARMS:
        warm = raw['warmup_seconds'][arm]
        times = raw['measured_seconds'][arm]
        require(len(warm)==3 and len(times)==10 and np.isfinite(warm+times).all() and min(warm+times)>0
                and np.median(times)==raw['median_seconds'][arm], 'Invalid interleaved latencies')
        memory = raw['memory'][arm]
        require(len(memory)==13 and [m['resident_modules'] for m in memory]==([1]+[2]*12 if arm=='stock' else [2]*13)
                and all(m['torch_peak_reserved_bytes']>=m['torch_peak_allocated_bytes']>0 and m['native_pool_peak_used_bytes']>0
                        for m in memory) and memory[0]['nvml_samples']>=2 and memory[0]['sampled_device_used_peak_bytes']>0,
                'Missing single/dual-resident memory evidence')
        stock_src = gatekeeper.shared.archived.public.OUT if arm=='stock' and ex['choice']['reuse'] else OUT
        for row,sig in zip(first,raw['rgb'][arm],strict=True):
            with Image.open(image_path(arm,row,directory=stock_src)) as im:
                require(cap.rgb_hash(im)==sig,'Clock image diverges from its ordinary FID sample')
    require(raw['ratio']==raw['median_seconds']['selected']/raw['median_seconds']['stock'],'Incorrect final latency ratio')
    return raw


def close(choice):
    for name in ('ordinary','execution.json','native_probe.json','quality.json','latency.json'):
        require(not (OUT/name).exists(),'Unexpected final allocations after a closed gate')
    freeze(OUT/'completion.json',dict(status='closed',reason=choice['reason'],n=0,new_images=0,reused_images=0,
                                      warmups=0,timed=0,decision=digest(OUT/'decision.json')))


def complete(rows,raw):
    ex = read(OUT/'execution.json')
    n = len(rows)
    freeze(OUT/'completion.json',dict(status='measured',n=n,new_images=n*len(ex['arms']),
                reused_images=n if ex['choice']['reuse'] else 0,warmups=6,timed=20,decision=digest(OUT/'decision.json'),
                quality=digest(OUT/'quality.json'),clock=digest(OUT/'latency.json'),ratio=raw['ratio']))


def publish(choice):
    parent = read(PARENT/'confirmation.json')
    end = read(OUT/'completion.json')
    lines = ['# SANA 末步 FF-UP 的 MJHQ5000 终评','',
             '候选权重来自原生 NVFP4 SANA-1.6B。120 条训练提示的生成图像 FID 决定最后一次去噪调用中第 19 块的 rank-32 UP 权重。','']
    if choice['delta400'] is not None:
        lo,hi = parent['t95']
        lines += [f"独立的 400 条提示上，发行版 FID 为 {parent['scores']['stock']:.6f}，候选为 {parent['scores']['selected']:.6f}。"
                  f"候选减发行版为 {choice['delta400']:+.6f}，十组配对删组的近似 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。"
                  f"两者单图中位延迟比为 {choice['ratio400']:.6f}。[400 图像与时钟记录](../ff_up_fid_v1/confirmation.json)",'']
    if choice['promote']:
        q = read(OUT/'quality.json')
        t = read(OUT/'latency.json')
        lines += [f"终评使用共同的 5,000 条提示和 MJHQ 参考图像。新生成 {end['new_images']} 张，复用了 {end['reused_images']} 张。",'',
                  '| 部署 | FID5000 | 单图中位秒 | 首次预热采样的整卡显存峰值（GiB） |',
                  '|---|---:|---:|---:|']
        for arm in ARMS:
            peak = t['memory'][arm][0]['sampled_device_used_peak_bytes']/(1024**3)
            lines += [f"| {arm} | {q['scores'][arm]['fid']:.6f} | {t['median_seconds'][arm]:.6f} | {peak:.3f} |"]
        lo,hi = q['t95']
        lines += ['',f"候选减发行版 ΔFID 为 {q['delta']:+.6f}，近似 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。"
                  f"延迟比为 {t['ratio']:.6f}。两组各预热 3 次，同场交错计时 10 次。首次预热的 stock 使用一个原生模块，selected 使用两个。"
                  '整卡显存为每 10 ms 的采样峰值。原始记录还列出每次调用的 PyTorch 分配峰值与 CUDA 异步内存池峰值。'
                  '[特征与 FID](quality.json) · [原始耗时与内存](latency.json)','']
    else:
        why = {'fid400':'候选 FID400 未严格低于发行版','latency400':'候选的中位延迟比超过 1.05','stock_selected':'训练 FID 选择了发行版'}
        lines += [why[choice['reason']]+'，按预先登记的规则关闭终评。终评生成和复用图像均为 0 张，预热和计时均为 0 次。'
                  '未测量该候选的 FID5000 或终评显存。','']
    lines += ['[预先登记的晋级规则](design.md) · [晋级判定](decision.json) · [终评记录](completion.json)']
    atomic_write_text(OUT/'report.md','\n'.join(lines)+'\n')


def run(stage):
    rows,plan = prepare()
    if stage=='prepare':
        return
    choice = gate(plan,full=stage in ('gate','verify'))
    if not choice['promote']:
        close(choice)
    elif stage=='quality':
        quality(rows,plan,replay=(OUT/'quality.json').is_file())
    elif stage in ('time','verify'):
        if stage=='verify':
            require((OUT/'completion.json').is_file(),'Missing final completion')
            quality(rows,plan,replay=True)
        raw = clocks(rows,plan,replay=stage=='verify')
        complete(rows,raw)
    if stage=='verify':
        publish(choice)
        path = OUT/'completion.json'
        atomic_write_text(OUT/'verified.sha256',digest(path)+'  '+rel(path)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gate','quality','time','verify'))
    args = parser.parse_args()
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.stage)
