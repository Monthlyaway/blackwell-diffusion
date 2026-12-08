"""Authenticate two genuine SANA prefix realizations and render the missing physical-head cell."""
import argparse
import fcntl
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.functional import linear

import sana_ff_up_fid as ff
import sana_physical_head_capture as head
from flux_lite_qkv_protocol import digest, read, require, seal
from single_image_io import atomic_save_png


ROOT = head.ROOT
OUT = ROOT/'results/sana/coupled_prefix_fid_v1'
ALT = head.OUT/'candidate_head.safetensors'
FRESH = ROOT/'results/sana/paired_physical_head400_v1'
CAP = head.cap
B_KEYS = {'codes','scales','rank','residual','gate','temb','history0','history1','sample'}
A_KEYS = {'hidden','branch_output','velocity','stock_latent','history0','history1','sample'}


def rel(path):
    return str(path.relative_to(ROOT))


def tensor_keys(path):
    with safe_open(path,framework='pt',device='cpu') as f:
        return {k:[f.get_slice(k).get_dtype(), f.get_slice(k).get_shape()] for k in f.keys()}


def file_entry(path, expected):
    actual = digest(path)
    require(actual == expected, 'Changed archive file '+str(path))
    return dict(path=rel(path),sha256=actual)


def inventory():
    rows = read(CAP.OUT/'train120.json')
    spec = read(CAP.OUT/'capture_protocol.json')
    ha, hs, hp = [read(head.OUT/name) for name in ('capture.json','selection.json','proposal.json')]
    ba = read(ff.OUT/'isolated_capture120.json')
    hproto, fproto = digest(head.OUT/'protocol.json'),digest(ff.OUT/'protocol.json')
    require(len(rows)==ha['n']==hs['n']==ba['n']==120 and len({(r['id'],r['seed']) for r in rows})==120 and
            hs['winner']=='candidate' and ha['protocol']==hs['protocol']==hproto and
            hp['candidate']==digest(ALT) and hs['proposal']==digest(head.OUT/'proposal.json') and
            fproto==ba['protocol'] and spec['panel_sha256']==digest(CAP.OUT/'train120.json') and
            ba['ordered_ids']==[r['id'] for r in rows], 'Different frozen panel, realization or physical head')
    require(read(ff.OUT/'protocol.json')['actual_native_release']==spec['stock_transformer'] and
            read(head.OUT/'protocol.json')['settings']==spec['settings'] and
            read(head.OUT/'protocol.json')['sources'][rel(CAP.OUT/'capture_protocol.json')]==digest(CAP.OUT/'capture_protocol.json'),
            'Different generator settings')
    physical = {k:load_file(str(path)) for k,path in [('stock',head.STOCK),('candidate',ALT)]}
    require(all(set(p)=={'weight','bias'} and p['weight'].shape==(32,2240) and p['bias'].shape==(32,) and
                all(x.dtype==torch.bfloat16 for x in p.values()) for p in physical.values()) and
            torch.equal(physical['stock']['bias'],physical['candidate']['bias']) and
            not torch.equal(physical['stock']['weight'],physical['candidate']['weight']), 'Wrong physical BF16 heads')
    auth, layouts = [], {}
    for i,r in enumerate(rows):
        a_marker = head.marker(r)
        a = read(a_marker)
        br, bg, b_marker = ff.paths(r)
        b = read(b_marker)
        c_marker = head.OUT/'candidate_rows'/(r['filename']+'.json')
        c = read(c_marker)
        require(a['protocol']==hproto and b['protocol']==fproto and c['stock']==digest(a_marker) and
                ba['ordered_capture_sha256'][i]==digest(b_marker) and ha['rows'][i]==digest(a_marker) and
                a['embedding_sha256']==b['embedding'] and
                all((q['id'],q['seed'])==(r['id'],r['seed']) for q in (a,b,c)) and
                a['png']==ha['pngs'][i] and c['image']==hs['pngs'][i] and c['proposal']==hs['proposal'] and
                a['calls']==b['trace']['native_calls']==20 and b['trace']['mode']==ba['mode'] and
                b['trace']['exact']==dict(gemm=True,gate=True,cfg=True,solver=True,rgb=True), 'Unmatched stock origins')
        ap = head.local(r,'states')
        ar = tensor_keys(ap)
        if a['smoke']:
            require(ar.pop('live_probe_output') == ar['branch_output'], 'Wrong extra smoke probe')
        bl = tensor_keys(br)
        require(set(ar)==A_KEYS and set(bl)==B_KEYS and (not layouts or layouts==dict(a=ar,b=bl)),
                'Changed suffix tensor schema')
        layouts = dict(a=ar,b=bl)
        auth.append(dict(id=r['id'],seed=r['seed'],embedding=b['embedding'],a_capture=digest(a_marker),
                    a_render=digest(c_marker),b_capture=digest(b_marker),a_state=file_entry(ap,a['tensors']),
                    b_state=file_entry(br,b['state']),a_stock=file_entry(head.local(r,'stock_png'),a['png']),
                    a_candidate=file_entry(head.LOCAL/'candidate_png'/(r['filename']+'.png'),c['image']),
                    b_stock=file_entry(bg,b['png']),ref=file_entry(Path(r['reference_image']),spec['references_sha256'][i]),
                    stock_rgb_different=a['stock_rgb']!=b['trace']['stock_rgb'],
                    stock_latent_different=a['stock_latent']!=b['trace']['latent']))
    fresh_rows = read(FRESH/'confirm400.json')
    require(len(fresh_rows)==400 and not {r['id'] for r in fresh_rows} & {r['id'] for r in rows},
            'Fresh400 overlaps training')
    archived = read(FRESH/'capture.json')
    ordinary = read(CAP.midpoint.CONFIRM)
    require(len(ordinary)==400 and len(archived['captures'])==400 and archived['new_ordinary_prefixes']==400 and
            len(list((FRESH/'states').glob('*.safetensors')))==400 and
            not {r['id'] for r in fresh_rows} & {r['id'] for r in ordinary}, 'Invalid secondary panel inventory')
    channel_state = tensor_keys(CAP.tensor_path(rows[0]))
    require('hidden' not in channel_state and 'current_velocity' in channel_state,'Channel archive schema changed')
    paths = [OUT/'design.md',Path(__file__),Path(__file__).with_name('sana_coupled_prefix_score.py'), ALT,head.STOCK,
             CAP.OUT/'train120.json',CAP.OUT/'capture_protocol.json',CAP.PARENT,head.OUT/'protocol.json',
             head.OUT/'capture.json',head.OUT/'proposal.json',head.OUT/'selection.json',
             ff.OUT/'protocol.json',ff.OUT/'isolated_capture120.json',ff.OUT/'geometry.json',ff.OUT/'stock_up.safetensors',
             Path(ff.probe.__file__),Path(head.__file__),Path(CAP.__file__),FRESH/'protocol.json',FRESH/'capture.json',
             FRESH/'confirm400.json',CAP.midpoint.CONFIRM,ROOT/'results/fid_protocol/real_fit2500/protocol.json']
    result = dict(n=len(rows),prefixes=['physical_head_fid_v1','ff_up_fid_v1'],release=spec['stock_transformer'],
                  solver_settings=spec['settings'],mode=ba['mode'],changed_head_words=int(torch.count_nonzero(
                  physical['stock']['weight']!=physical['candidate']['weight'])),tensor_layout=layouts,
                  shape_only_channel_state=channel_state,ordered=auth,
                  different_stock_rgb=sum(i['stock_rgb_different'] for i in auth),
                  different_stock_latent=sum(i['stock_latent_different'] for i in auth),
                  panel400=dict(paired_prefix_count=400,paired_prompt_count=400,
                  ordinary_confirm_count=len(ordinary),ordinary_vs_paired_prompt_overlap=0),
                  sources={rel(p):digest(p) for p in paths})
    seal(OUT/'inventory.json', result)
    return rows, spec, result


def output(row):
    return OUT/'images/b_candidate'/(row['filename']+'.png')


def ticket(row):
    return OUT/'rows'/(row['filename']+'.json')


def verify_row(row, auth, run):
    rec = read(ticket(row))
    require(rec['run']==run and rec['id']==row['id'] and rec['seed']==row['seed'] and
            rec['b_capture']==auth['b_capture'] and rec['png']==file_entry(output(row),rec['png']['sha256']) and
            rec['stock_rgb']==read(ff.paths(row)[2])['trace']['stock_rgb'], 'Different replayed B quartet')
    return digest(ticket(row))


def verify_generation(rows, inv, run):
    require(set((OUT/'rows').glob('*.json'))=={ticket(row) for row in rows} and
            set((OUT/'images/b_candidate').glob('*.png'))=={output(row) for row in rows}, 'Foreign or missing PNGs')
    return dict(inventory=run,n=len(rows),ordered=[verify_row(row,a,run) for row,a in zip(rows,inv['ordered'],strict=True)],
                new_full_trajectories=0,stock_suffix_replays=len(rows),candidate_suffix_replays=len(rows))


@torch.inference_mode()
def render():
    rows,spec,inv = inventory()
    run = digest(OUT/'inventory.json')
    if (OUT/'generated.json').exists():
        require(read(OUT/'generated.json')==verify_generation(rows,inv,run), 'Changed complete replay')
        return
    head.cap.midpoint.prepare_device()
    pipe = ff.public_pipeline()
    stock = head.saved_head()
    trans=pipe.transformer
    require(torch.equal(trans.proj_out.weight.cpu(),stock['weight']) and
            torch.equal(trans.proj_out.bias.cpu(),stock['bias']), 'Unexpected deployed stock head')
    cand=load_file(str(ALT),device='cuda')
    stock_up,_=ff.weights()
    up=stock_up.cuda()
    w=ff.probe.native_weights()
    for row,a in zip(rows,inv['ordered'],strict=True):
        if ticket(row).exists():
            verify_row(row,a,run)
            continue
        state=load_file(str(ROOT/a['b_state']['path']),device='cuda')
        trace=read(ff.paths(row)[2])['trace']
        values=ff.probe.point_output(state,w,up)
        require(CAP.tensor_hash(values)==trace['ff'],'Stock FF GEMM differs from B capture')
        hidden=ff.probe.gated(values,state['gate'],state['residual'],inv['mode'])
        norm=trans.norm_out(hidden,state['temb'],trans.scale_shift_table)
        original=ff.probe.geom.guided_head(trans.proj_out(norm))
        z=head.replay(original,state,spec)
        stock_rgb=CAP.rgb_hash(CAP.decode(pipe,z))
        with Image.open(ROOT/a['b_stock']['path']) as im:
            require(CAP.tensor_hash(z)==trace['latent'] and stock_rgb==trace['stock_rgb']==CAP.rgb_hash(im),
                    'Stock B solver or RGB does not exactly replay')
        new_tokens=linear(norm,cand['weight'],cand['bias'])
        new_z=head.replay(ff.probe.geom.guided_head(new_tokens),state,spec)
        candidate=CAP.decode(pipe,new_z)
        path=output(row)
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_save_png(candidate,path)
        seal(ticket(row),dict(id=row['id'],seed=row['seed'],run=run,b_capture=a['b_capture'],png=file_entry(path,digest(path)),
                              stock_rgb=stock_rgb,stock_ff=trace['ff'],candidate_latent=CAP.tensor_hash(new_z)))
    seal(OUT/'generated.json',verify_generation(rows,inv,run))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('inventory','render'))
    stage=parser.parse_args().stage
    with (OUT/'.study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stage=='inventory':
            _,_,result=inventory()
            print('Independent stock RGBs',result['different_stock_rgb'],'of',result['n'])
        else:
            render()
