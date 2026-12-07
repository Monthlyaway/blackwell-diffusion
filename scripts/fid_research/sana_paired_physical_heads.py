"""Render and compare three frozen physical SANA heads on common ordinary native prefixes."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from atomic_metadata import atomic_write_text
import sana_cfg_image_fid as cfg
import sana_physical_head_capture as phys
import sana_paired_physical_panel as panel

OUT, ROOT = panel.OUT, panel.ROOT
cap, head = phys.cap,phys.cap.head
read, digest, require, freeze = head.read,head.digest,head.require,head.freeze
ARMS = ('stock','matched','anchored')
PROTOCOL = 'a1b24dd329ff0f9f2c22d715e2ff777a8ae24ed8507176120e43a3b9f37a82d8'
WEIGHTS = dict(stock=phys.STOCK,matched=panel.MATCHED/'candidate_head.safetensors',anchored=panel.ANCHORED/'candidate_head.safetensors')


def rel(p):
    return str(p.resolve().relative_to(ROOT))


def weights(device):
    values = {a:load_file(str(p),device=device) for a,p in WEIGHTS.items()}
    for v in values.values():
        require(set(v)=={'weight','bias'} and v['weight'].shape==(32,2240) and v['bias'].shape==(32,)
                and all(t.dtype==torch.bfloat16 and torch.isfinite(t).all() for t in v.values())
                and torch.equal(v['bias'],values['stock']['bias']), 'Changed BF16 projections')
    return values


def prepare():
    plan = read(OUT/'protocol.json')
    spec = read(cap.OUT/'capture_protocol.json')
    rows = read(OUT/'confirm400.json')
    groups = cfg.study.groups(rows)
    require(digest(OUT/'protocol.json')==PROTOCOL and digest(OUT/'confirm400.json')==plan['manifest']
            and digest(OUT/'prior_inventory.json')==plan['inventory'] and all(digest(ROOT/p)==h for p,h in plan['sources'].items())
            and len({r['id'] for r in rows})==len(rows)==400 and cfg.objhash(groups.tolist())==plan['groups']
            and cfg.objhash([digest(Path(r['reference_image'])) for r in rows])==plan['references'],
            'Study sources or ordered prompts differ from frozen fresh cohort')
    require(cfg.study.policy()==spec['scorer'] and spec['stock_transformer']==head.stock.release_identity()
            and spec['wheel']==head.fit.cap.repeat.wheel() and all(digest(ROOT/p)==h for p,h in spec['code'].items()),
            'Changed original-wheel stock, traced pipeline, generation or feature contract')
    sources = [Path(__file__),Path(phys.__file__),Path(phys.geom.__file__),Path(cfg.__file__),Path(panel.__file__)]
    sources += [Path(f.__code__.co_filename) for f in (cap._save_tensors,phys.old.save_bank,phys.gaussian_fid,head.panels.embeddings)]
    freeze(OUT/'implementation.json',dict(protocol=PROTOCOL,code={rel(p):digest(p) for p in sources},
           physical={a:head.word_ids(v) for a,v in weights('cpu').items()},scorer=spec['scorer'],
           timesteps=spec['timesteps'],sigmas=spec['sigmas'],settings=spec['settings'],native=spec['stock_transformer'],wheel=spec['wheel']))
    return rows,spec


def tensor_path(row):
    return OUT/'states'/(row['filename']+'.safetensors')


def png(row,arm):
    return OUT/'images'/arm/(row['filename']+'.png')


def receipt(row,kind):
    return OUT/kind/(row['filename']+'.json')


def capture_exists(row,run,embed):
    marker = receipt(row,'captures')
    if not marker.exists():
        return False
    rec = read(marker)
    require(rec['run']==run and rec['row']==cfg.objhash(row) and rec['embedding']==embed and rec['calls']==20
            and rec['state']==digest(tensor_path(row)) and rec['png']==digest(png(row,'stock')) and
            rec['stock_rgb']==rec['replay_rgb'] and rec['stock_latent']==rec['replay_latent'], 'Changed held-out stock realization')
    return True


@torch.inference_mode()
def capture(pipe,row,spec,embedding,run):
    if capture_exists(row,run,embedding):
        return
    layer,solver = pipe.transformer.proj_out,pipe.scheduler
    require(type(layer) is torch.nn.Linear and type(solver) is cap.DPMSolverMultistepScheduler,
            'Different released output layer or solver')
    calls,ticks,states = [],[],{}
    stride = None
    def observe(module,args,result):
        nonlocal stride
        calls.append(len(calls)+1)
        require(len(calls)<=20 and module is layer, 'Extra physical head invocation')
        if len(calls)==20:
            x = args[0]
            require(x.shape==(2,1024,2240) and x.dtype==result.dtype==torch.bfloat16 and result.shape==(2,1024,32),
                    'Wrong final physical head input')
            stride = list(x.stride())
            states.update(hidden=x.detach().contiguous().clone(),branch_output=result.detach().contiguous().clone())
    step = solver.step
    @wraps(step)
    def observed_step(velocity,t,sample,*args,**kwargs):
        n = len(ticks)
        ticks.append(t.detach())
        require(len(calls)==n+1 and velocity.dtype==sample.dtype==torch.float32,'Wrong solver order')
        if n==19:
            require(solver.step_index==19 and solver.lower_order_nums==2,'Wrong terminal solver history')
            states.update(velocity=velocity.detach().clone(), sample=sample.detach().clone(),
                          history0=solver.model_outputs[0].detach().clone(),history1=solver.model_outputs[1].detach().clone())
        value = step(velocity,t,sample,*args,**kwargs)
        if n==19:
            states['stock_latent'] = value[0].detach().clone()
        return value
    with ExitStack() as stack:
        stack.enter_context(layer.register_forward_hook(observe))
        stack.enter_context(patch.object(solver,'step',observed_step))
        img = phys.generate_one(pipe,'sana',row,1024,20)
    require(calls==list(range(1,21)) and torch.stack(ticks).tolist()==spec['timesteps'] and solver.sigmas.tolist()==spec['sigmas']
            and pipe.guidance_scale==4.5 and int(pipe.transformer.config.patch_size)==1,'Changed native trajectory settings')
    cap._save_tensors(tensor_path(row),states)
    on_disk = load_file(str(tensor_path(row)),device='cuda')
    latent,branch_output,flow = phys.replay_from_head(on_disk,stride,layer.state_dict(),spec)
    require(torch.equal(branch_output,on_disk['branch_output']) and torch.equal(flow,on_disk['velocity'])
            and torch.equal(latent,on_disk['stock_latent']),'Stored physical stock head, CFG or solver fails exact replay')
    rgb = cap.rgb_hash(img)
    replay_rgb = cap.rgb_hash(cap.decode(pipe,latent))
    require(rgb==replay_rgb,'Stored stock trajectory fails exact decoded RGB replay')
    output = png(row,'stock')
    output.parent.mkdir(parents=True,exist_ok=True)
    phys.atomic_save_png(img,output)
    with Image.open(output) as written:
        require(cap.rgb_hash(written)==rgb,'Serialized ordinary stock pixels differ')
    freeze(receipt(row,'captures'),dict(run=run,row=cfg.objhash(row),embedding=embedding,calls=len(calls),
           state=digest(tensor_path(row)),png=digest(output),stride=stride,stock_rgb=rgb,replay_rgb=replay_rgb,
           stock_latent=phys.tensor_sha(on_disk['stock_latent']),replay_latent=phys.tensor_sha(latent),process=head.process_id()))


def check_render(row,run):
    rec = read(receipt(row,'rendered'))
    captured = read(receipt(row,'captures'))
    require(rec['run']==run and rec['capture']==digest(receipt(row,'captures')) and len(rec['process'])==3
            and captured['run']==run and captured['row']==cfg.objhash(row) and rec['png']['stock']==captured['png']
            and rec['rgb']['stock']==captured['stock_rgb'] and rec['latents']['stock']==captured['stock_latent']
            and set(rec['png'])==set(rec['rgb'])==set(rec['latents'])==set(rec['outputs'])==set(ARMS)
            and all(digest(png(row,a))==rec['png'][a] for a in ARMS),'Different held-out RGB or terminal realization')
    for a in ARMS:
        with Image.open(png(row,a)) as img:
            require(img.format=='PNG' and cap.rgb_hash(img)==rec['rgb'][a],'Wrong rendered pixels')
    return rec


@torch.inference_mode()
def render_row(pipe,row,spec,physical,run):
    if receipt(row,'rendered').is_file():
        check_render(row,run)
        return
    capture_rec = read(receipt(row,'captures'))
    require(capture_rec['run']==run and capture_rec['state']==digest(tensor_path(row)),'Wrong terminal prefix')
    states = load_file(str(tensor_path(row)),device='cuda')
    prefixes = dict(stock=capture_rec['stock_latent'])
    image_hashes = dict(stock=capture_rec['stock_rgb'])
    outputs = dict(stock=phys.tensor_sha(states['branch_output']))
    for arm in ARMS[1:]:
        latent,branch,_ = phys.replay_from_head(states,capture_rec['stride'],physical[arm],spec)
        result = cap.decode(pipe,latent)
        path = png(row,arm)
        path.parent.mkdir(parents=True,exist_ok=True)
        phys.atomic_save_png(result,path)
        prefixes[arm],outputs[arm],image_hashes[arm] = phys.tensor_sha(latent),phys.tensor_sha(branch),cap.rgb_hash(result)
    freeze(receipt(row,'rendered'),dict(run=run,capture=digest(receipt(row,'captures')),latents=prefixes,outputs=outputs,rgb=image_hashes,
           png={a:digest(png(row,a)) for a in ARMS},process=head.process_id()))
    check_render(row,run)


def live(rows,spec,stage):
    cap.midpoint.prepare_device()
    embeddings = head.panels.embeddings(rows,encode=True)
    hashes = [digest(head.panels.CACHE/(cap.encoder_cache_key(r)+'.pt')) for r in rows]
    require(cfg.objhash(hashes)==embeddings,'Unmatched cached text embeddings')
    freeze(OUT/'execution.json',dict(implementation=digest(OUT/'implementation.json'),protocol=PROTOCOL,embeddings=embeddings,
           references=read(OUT/'protocol.json')['references'],device=torch.cuda.get_device_name()))
    run = digest(OUT/'execution.json')
    pipe = cap.baseline.native_pipe(read(cap.PARENT))
    physical = weights('cuda')
    require(head.word_ids(pipe.transformer.proj_out.state_dict())==head.word_ids(physical['stock']),'Wrong resident stock head')
    path = OUT/'smoke.json'
    if stage=='smoke':
        r = rows[0]
        capture(pipe,r,spec,hashes[0],run)
        freeze(path,dict(run=run,id=r['id'],capture=digest(receipt(r,'captures'))))
        return
    require(read(path)==dict(run=run,id=rows[0]['id'],capture=digest(receipt(rows[0],'captures'))),'Missing native stock smoke')
    for i,(r,e) in enumerate(zip(rows,hashes,strict=True)):
        capture(pipe,r,spec,e,run)
        render_row(pipe,r,spec,physical,run)
        if (i+1)%40==0:
            print('Common native prefixes',i+1,'/',len(rows),flush=True)
    freeze(OUT/'capture.json',dict(run=run,n=len(rows),new_ordinary_prefixes=len(rows),terminal_alternate_pngs=2*len(rows),
           captures=[digest(receipt(r,'captures')) for r in rows],rendered=[digest(receipt(r,'rendered')) for r in rows]))


def check_sources(rows):
    done = read(OUT/'capture.json')
    run = digest(OUT/'execution.json')
    plan = read(OUT/'protocol.json')
    emb = [digest(head.panels.CACHE/(cap.encoder_cache_key(r)+'.pt')) for r in rows]
    require(read(OUT/'execution.json')==dict(implementation=digest(OUT/'implementation.json'),protocol=PROTOCOL,
            embeddings=cfg.objhash(emb),references=plan['references'],device='NVIDIA GeForce RTX 5090') and
            done == dict(run=run,n=len(rows),new_ordinary_prefixes=len(rows),terminal_alternate_pngs=2*len(rows),
                  captures=[digest(receipt(r,'captures')) for r in rows],rendered=[digest(receipt(r,'rendered')) for r in rows]),
            'Different native generation session, embeddings, source states or images')
    for r,e in zip(rows,emb,strict=True):
        require(capture_exists(r,run,e), 'Missing physical stock row')
        check_render(r,run)
    require(read(OUT/'smoke.json')==dict(run=run,id=rows[0]['id'],capture=done['captures'][0]),'Smoke and run did not share the first prefix')


def extract(rows):
    cap.midpoint.prepare_device()
    check_sources(rows)
    paths = {a:[png(r,a) for r in rows] for a in ARMS}
    paths['reference'] = [Path(r['reference_image']) for r in rows]
    with phys.score_precision():
        evaluator = phys.ImageEvaluator(device='cuda',batch_size=8)
        features = {a:evaluator.fid_features(v) for a,v in paths.items()}
    require(all(v.shape==(400,2048) and v.dtype==np.float32 and np.isfinite(v).all() for v in features.values()),
            'Wrong native image feature banks')
    bank = OUT/'features.npz'
    phys.old.save_bank(bank,ids=np.asarray([r['id'] for r in rows]),groups=cfg.study.groups(rows),**features)
    freeze(OUT/'extraction.json',dict(bank=digest(bank),capture=digest(OUT/'capture.json'),n=len(rows),scorer=cfg.study.policy(),
           image_sha256={a:cfg.objhash([digest(p) for p in v]) for a,v in paths.items()}))


def statistics(banks,labels):
    table = cfg.sample_scores(banks,labels,ARMS)
    independent = {a:phys.gaussian_fid(banks[a],banks['reference']) for a in ARMS}
    head.verify_numbers(independent,table[0])
    pairs = {a+'_minus_'+b:cfg.contrast(table,{a:1,b:-1}) for a,b in
             [('anchored','matched'),('matched','stock'),('anchored','stock')]}
    return dict(scores=table[0],independent=independent,deleted=table[1:],contrasts=pairs)


def evaluate(rows):
    check_sources(rows)
    file = OUT/'features.npz'
    ext = read(OUT/'extraction.json')
    hashes = {a:cfg.objhash([digest(png(r,a)) for r in rows]) for a in ARMS}
    hashes['reference'] = read(OUT/'protocol.json')['references']
    require(ext==dict(bank=digest(file),capture=digest(OUT/'capture.json'),n=400,scorer=cfg.study.policy(),image_sha256=hashes),
            'Different real photographs, terminal images or official feature extraction')
    with np.load(file,allow_pickle=False) as f:
        labels = f['groups']
        require(f['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(labels,cfg.study.groups(rows))
                and set(f.files)=={'ids','groups','reference',*ARMS},'Feature bank prompt order differs')
        banks = {k:f[k] for k in ('reference',*ARMS)}
    require(all(x.shape==(400,2048) and x.dtype==np.float32 and np.isfinite(x).all() for x in banks.values()),'Invalid feature matrix')
    report = dict(**statistics(banks,labels),primary='anchored_minus_matched',references=hashes['reference'],n=len(rows),
                  protocol=PROTOCOL,extraction=digest(OUT/'extraction.json'),clock=None,new_quality_images=1200)
    head.store_result(OUT/'result.json',report)
    return read(OUT/'result.json')


def publish(result):
    labels = dict(stock='发行版',matched='配对 FID120 拟合头',anchored='520 对 2,500 FD 拟合头')
    lines = ['# 新 MJHQ400 上的 SANA 共前缀输出头比较','',
             '每条提示独立执行一次发行版原生 NVFP4 的 20 步生成。保存末步头输入和求解器历史；发行版头重算的每条末步隐变量和解码 RGB 与原始生成逐值相同。'
             '两个冻结头复用同一条前缀，各自完成物理 BF16 GEMM、调度器更新和解码。','',
             '| 末步物理权重 | 共前缀图像 FID400 |','| --- | ---: |']
    lines += [f"| {labels[a]} | {result['scores'][a]:.6f} |" for a in ARMS]
    lines += ['','| 配对差 | ΔFID400 | 近似 95% 删组区间 |','| --- | ---: | --- |']
    for key,v in result['contrasts'].items():
        a,b = key.split('_minus_')
        lo,hi = v['t95']
        name = labels[a]+'减'+labels[b]+('（预定主比较）' if key==result['primary'] else '')
        lines.append(f"| {name} | {v['value']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ['', '特征为官方 clean Inception 2048 维输出，每个端点与同一批 400 张真实 JPEG 计算 FID。'
              '十次配对删组每次从十类中各移除四条。区间描述固定生成种子下的提示抽样敏感性。'
              '本次共前缀测量没有端到端延迟；该面板未参与调参。',
              '', '[预登记及数据排除](protocol.json) · [图像与特征核验](extraction.json) · [逐项统计](result.json)']
    path = OUT/'report.md'
    body = '\n'.join(lines)+'\n'
    if path.exists():
        require(path.read_text()==body,'Different paired report')
    else:
        atomic_write_text(path,body)
    freeze(OUT/'completion.json',dict(protocol=PROTOCOL,capture=digest(OUT/'capture.json'),extraction=digest(OUT/'extraction.json'),
           result=digest(OUT/'result.json'),report=digest(path),ordinary_stock_pngs=400,common_prefix_alternative_pngs=800))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('stage',choices=('prepare','smoke','capture','extract','evaluate','verify'))
    stage = arg.parse_args().stage
    with (OUT/'.run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        rows,spec = prepare()
        if stage=='prepare':
            return
        if stage in ('smoke','capture'):
            live(rows,spec,stage)
        elif stage=='extract':
            extract(rows)
        else:
            if stage=='verify':
                require((OUT/'completion.json').is_file(),'Missing original completed confirmation')
            publish(evaluate(rows))
            if stage=='verify':
                end = OUT/'completion.json'
                atomic_write_text(OUT/'verified.sha256',digest(end)+'  '+rel(end)+'\n')


if __name__=='__main__':
    main()
