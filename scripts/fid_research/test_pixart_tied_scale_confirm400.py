"""Exercise gate, physical aliases, packed checkpoint provenance, panel independence and resumable ordinary generation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

import pixart_tied_scale_confirm400 as study
from pixart_tied_scale_panel400 import register, PRIOR400
from pixart_terminal_gradient import digest, record
from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_scale import FP8, pack_scales


class TiedConfirmTest(unittest.TestCase):
    def test_gate_and_alias(self):
        scores=dict(svd32=60.,raw=59.,tied=59.-1e-6)
        self.assertFalse(study.gate(scores))
        self.assertTrue(study.gate(dict(scores,tied=58.999998)))
        self.assertFalse(study.gate(dict(scores,svd32=58.)))
        with self.assertRaises(ValueError):
            study.gate(dict(scores,tied=np.nan))
        orig=torch.tensor([1,4],dtype=torch.uint8).view(FP8)
        new=torch.tensor([1,5],dtype=torch.uint8).view(FP8)
        for raw,tied,expected in [(orig,new,['svd32','svd32','tied']), (new,new,['svd32','raw','raw'])]:
            roles,arms=study.distinct(dict(svd32=orig,raw=raw,tied=tied))
            self.assertEqual(list(roles.values()),expected)
            self.assertEqual(len(arms),len(set(expected)))

    def test_zero_and_tied_checkpoint(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            original=torch.full((1152,288),56,dtype=torch.uint8).view(FP8)
            chosen=original.clone()
            chosen.view(torch.uint8)[1,:]=57
            out=folder/'frozen_scales.safetensors'
            save_file(dict(original_scales=original,logical_scales=chosen),str(out))
            h0,h=sha_tensor(original),sha_tensor(chosen)
            trials=[dict(fraction=0.,fid=10.,weight=h0),dict(fraction=1.,fid=9.,weight=h,
                    changed_bytes=288,packed_sha256=sha_tensor(pack_scales(chosen)))]
            lock=dict(fit_count=400,design_sha256='protocol',fit_winner_index=1,fraction=1.,frozen_sha256=digest(out),training=trials)
            record(folder/'fit_selection.json',lock)
            spec=dict(fit_protocol_sha256={'tied':'protocol'},budgets=[0.,1.],original_scale_sha256=h0)
            with patch.dict(study.FITS,{'tied':folder}):
                _,_,w=study.load_winner('tied',spec)
                self.assertEqual(sha_tensor(w),h)
                trials[1]['packed_sha256']='incorrect'
                record(folder/'fit_selection.json',lock)
                with self.assertRaises(ValueError):
                    study.load_winner('tied',spec)

    def test_bind_raw_and_tied_selection_to_three_way_scores(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fits={k:root/k for k in ('tied','raw')}
            out=root/'confirm'
            original=torch.full((1152,288),56,dtype=torch.uint8).view(FP8)
            chosen=original.clone()
            chosen.view(torch.uint8)[12,:]=55
            raw_id,tied_id=sha_tensor(original),sha_tensor(chosen)
            design=dict(development_sha256='dev',development_real_sha256='reference',group_sha256='labels')
            locks={}
            for k,folder in fits.items():
                record(folder/'design.json',{'design':design})
                record(folder/'implementation.json',dict(protocol_sha256=digest(folder/'design.json'),sources={}))
                installed=chosen if k=='tied' else original.clone()
                ck=folder/'frozen_scales.safetensors'
                save_file(dict(logical_scales=installed,original_scales=original),str(ck))
                a=dict(fraction=0.,weight=raw_id,fid=10.,changed_bytes=0,changed_groups=0)
                b=dict(fraction=1.,weight=tied_id,fid=9. if k=='tied' else 11.,changed_bytes=288,
                       changed_groups=288,packed_sha256=sha_tensor(pack_scales(chosen)))
                win=int(k=='tied')
                lock=dict(design_sha256=digest(folder/'design.json'),fit_count=400,fit_winner_index=win,fraction=float(win),
                          training=[a,b],implementation_sha256=digest(folder/'implementation.json'))
                lock['frozen_sha256' if k=='tied' else 'checkpoint_sha256']=digest(ck)
                record(folder/'fit_selection.json',lock)
                locks[k]=lock
            raw,tied=fits['raw'],fits['tied']
            record(raw/'selection.json',dict(**locks['raw'],rerank_count=160,rerank_fid=12.,rerank_baseline_fid=12.,
                   fit_selection_sha256=digest(raw/'fit_selection.json')))
            fids=dict(svd32=12.,raw=12.,tied=11.)
            cmp=dict(status='measured',n=160,implementation_sha256=digest(tied/'implementation.json'),
                     selection_sha256=digest(tied/'fit_selection.json'),raw_selection_sha256=digest(raw/'selection.json'),
                     raw_archive_fid160=12.,manifest_sha256='dev',reference_features_sha256='reference',group_sha256='labels',
                     weights=dict(svd32=raw_id,raw=raw_id,tied=tied_id),scores={k:{'fid':v} for k,v in fids.items()},
                     contrasts={a+'_minus_'+b:{'fid':{'delta':fids[a]-fids[b]}} for a,b in study.PAIRS})
            record(tied/'comparison160.json',cmp)
            record(out/'implementation.json',{})
            record(out/'protocol.json',{})
            spec=dict(fit_protocol_sha256={k:digest(f/'design.json') for k,f in fits.items()},budgets=[0.,1.],original_scale_sha256=raw_id)
            with patch.dict(study.FITS,fits), patch.object(study,'OUT',out):
                passed,roles,physical=study.freeze(spec)
                self.assertTrue(passed)
                self.assertEqual(list(physical),['svd32','tied'])
                self.assertEqual(roles['raw'],'svd32')
                cmp['selection_sha256']='stale'
                record(tied/'comparison160.json',cmp)
                with self.assertRaises(ValueError):
                    study.freeze(spec)

    def test_skip_stops_before_gpu_and_generation(self):
        scores=dict(raw=12.,svd32=11.,tied=11.5)
        aliases={k:k for k in scores}
        with TemporaryDirectory() as temp, patch.object(study,'OUT',Path(temp)), patch.object(study,'freeze',return_value=(False,aliases,{})), \
             patch.object(study,'exclusive',side_effect=AssertionError('GPU use after failed gate')):
            record(study.OUT/'protocol.json',{})
            record(study.OUT/'selection.json',dict(development_fid=scores))
            study.execute([],None,{})
            marker=read(study.OUT/'completion.json')
            self.assertEqual((marker['status'],marker['ordinary_images'],marker['development_fid']),('skipped_development_gate',0,scores))

    def test_resume_and_pair_intervals(self):
        rg=np.random.default_rng(42)
        rows=[dict(id=f'id{i}',filename=f'f{i}',category='c',seed=i,reference_image=f'r{i}') for i in range(20)]
        arms=['svd32','tied']
        roles=dict(svd32='svd32',raw='svd32',tied='tied')
        schedule=study.orders(rows,arms,'tied-scale/generation')
        values={k:rg.normal(size=(20,8)) for k in ['reference',*arms]}
        with TemporaryDirectory() as temp, patch.object(study,'OUT',Path(temp)), \
             patch.object(study.headtohead,'ordinary',return_value=Image.new('RGB',(3,3))) as ordinary:
            sequence=study.generate(None,None,rows,schedule,'run')
            self.assertEqual([c.args[2] for c in ordinary.call_args_list],[k for r in rows for k in schedule[r['id']]])
            ordinary.reset_mock()
            self.assertEqual(study.generate(None,None,rows,schedule,'run'),sequence)
            ordinary.assert_not_called()
            study.png('svd32',rows[0]).unlink()
            study.generate(None,None,rows,schedule,'run')
            self.assertEqual(ordinary.call_count,2)
            def cache(path,ev,rows,paths,scoring,meta):
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(b'unit-test')
                return values[meta['source']]
            with patch.object(study,'cache_features',side_effect=cache):
                study.score(rows,np.arange(20)%10,roles,arms,'run',sequence,{},None)
            res=read(study.OUT/'fid.json')['contrasts']
            self.assertEqual(res['raw_minus_svd32']['intervals']['fid']['approximate_t95'],[0.,0.])
            hi=res['tied_minus_svd32']
            self.assertEqual(hi['full']['delta']['fid'],res['tied_minus_raw']['full']['delta']['fid'])
            self.assertEqual(len(hi['leave_group_out']),10)

    def test_frozen_manifest(self):
        rows,groups,spec=register()
        self.assertEqual(spec['remaining_before_sampling'],800)
        self.assertEqual(len(rows),400)
        self.assertEqual(set(np.bincount(groups)),{40})
        self.assertFalse({r['id'] for r in rows}&{r['id'] for r in read(PRIOR400/'manifest.json')})


if __name__=='__main__':
    unittest.main()
