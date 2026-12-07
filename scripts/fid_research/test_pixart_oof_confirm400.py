"""CPU checks for the registered OOF panel, step provenance, byte aliases and ordinary endpoint measurements."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

import pixart_oof_confirm400 as study
from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import pack_up
from pixart_up_fit import FRACTIONS


def fit_files(full,fit,pick):
    options=[torch.full((1152,32),v,dtype=torch.bfloat16) for v in range(len(FRACTIONS))]
    ids=[sha_tensor(w) for w in options]
    fitted=[[f'f{j}-{i}' for i in range(200)] for j in range(2)]
    record(fit/'design.json',dict(design=dict(fold_ids=fitted)))
    record(full/'design.json',dict(fractions=FRACTIONS))
    full400=[dict(fraction=v,logical_sha256=ids[i],packed_sha256=sha_tensor(pack_up(options[i])),fid400_to_2500=100-i) for i,v in enumerate(FRACTIONS)]
    record(fit/'preflight.json',dict(full_training_winner=4,full400=full400,design_sha256=digest(fit/'design.json')))
    pre=digest(fit/'preflight.json')
    curves=[]
    for j in (0,1):
        path=fit/f'fold{j}'
        curve=[dict(fraction=v,weight=h,validation_fid200_to_2500=130+abs(i-pick)+j) for i,(v,h) in enumerate(zip(FRACTIONS,ids))]
        curves.append(curve)
        record(path/'direction.json',dict(run=pre,fit_ids_sha256=study.objhash(fitted[j]),candidate_sha256=ids))
        record(path/'validation.json',dict(run=pre,n=200,direction_sha256=digest(path/'direction.json'),
                                          heldout_ids_sha256=study.objhash(fitted[1-j]),curve=curve))
    for folder,i in [(full,4),(fit,pick)]:
        save_file(dict(original_up=options[0].clone(),logical_up=options[i].clone()),str(folder/'frozen_up.safetensors'))
    common=dict(design_sha256=digest(full/'design.json'),fit_winner_index=4,fraction=FRACTIONS[4],
                checkpoint_sha256=digest(full/'frozen_up.safetensors'))
    record(full/'fit_selection.json',dict(**common,training=[dict(fraction=v,weight=ids[i],fid=100-i) for i,v in enumerate(FRACTIONS)]))
    record(fit/'fit_selection.json',dict(design_sha256=digest(fit/'design.json'),preflight_sha256=pre,fold_validation_curves=curves,
        mean_heldout_fid200_to_2500=study.select_step(curves)[1],fit_winner_index=pick,fraction=FRACTIONS[pick],
        refit_full400=full400[pick],full_training_winner=full400[4],original=full400[0],logical_up_sha256=ids[pick],
        packed_up_sha256=full400[pick]['packed_sha256'],checkpoint_sha256=digest(fit/'frozen_up.safetensors'),
        fold_receipts=[digest(fit/f'fold{j}'/'validation.json') for j in (0,1)]))
    return dict(training_fit_sha256=digest(fit/'design.json'),old_training_sha256=digest(full/'design.json'),
                original_up_sha256=ids[0],old_fit_lock_sha256=digest(full/'fit_selection.json'))


class OOFConfirmTest(unittest.TestCase):
    def test_actual_locked_manifest_and_preflight(self):
        rows,labels,plan=study.register()
        self.assertEqual(len(rows),400)
        self.assertEqual(np.bincount(labels).tolist(),[40]*10)
        self.assertEqual(plan['arms'],study.ROLES)
        self.assertEqual(read(study.FIT/'preflight.json')['full400'][0]['logical_sha256'],plan['original_up_sha256'])

    def test_frozen_aliases_and_reject_changed_fold(self):
        for pick,expected in [(0,study.BASE),(4,study.TRAIN),(2,study.OOF)]:
            with TemporaryDirectory() as tmp, ExitStack() as ctx:
                root=Path(tmp)
                full,fit,out=[root/k for k in ('full','fit','confirmation')]
                for key,val in [('FULL',full),('FIT',fit),('OUT',out)]:
                    ctx.enter_context(patch.object(study,key,val))
                plan=fit_files(full,fit,pick)
                record(out/'protocol.json',dict(design=plan))
                record(out/'implementation.json',{})
                roles,weights=study.freeze(plan)
                self.assertEqual(roles[study.OOF],expected)
                self.assertEqual(len(weights),len(set(roles.values())))
                p=fit/'fold1/validation.json'
                doc=read(p)
                doc['heldout_ids_sha256']='stale'
                record(p,doc)
                with self.assertRaisesRegex(ValueError,'validation rows'):
                    study.freeze(plan)

    def test_ordinary_resume_and_alias_contrast(self):
        rows=[dict(id=f'id{i}',seed=i,filename=f'f{i}',reference_image=f'real{i}',category=str(i%10)) for i in range(20)]
        arms=[study.BASE,study.TRAIN]
        roles=dict(zip(study.ROLES,[study.BASE,study.TRAIN,study.BASE]))
        order=study.orders(rows,arms,'oof400/ordinary')
        with TemporaryDirectory() as tmp, patch.object(study,'OUT',Path(tmp)), \
             patch.object(study.ordinary,'ordinary',return_value=Image.new('RGB',(3,3))) as render:
            rr=study.render(None,None,rows,order,'run')
            self.assertEqual([c.args[2] for c in render.call_args_list],[k for r in rows for k in order[r['id']]])
            render.reset_mock()
            self.assertEqual(study.render(None,None,rows,order,'run'),rr)
            render.assert_not_called()
            rg=np.random.default_rng(12)
            x={k:rg.normal(size=(20,4)) for k in ['reference',*arms]}
            def cache(path,_ev,_rows,_images,_policy,meta):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'features')
                return x[meta['source']]
            with patch.object(study,'cache_features',side_effect=cache):
                study.score(rows,np.arange(20)%10,roles,arms,'run',rr,{},None)
            out=read(study.OUT/'fid.json')
            self.assertEqual(len(out['contrasts']),3)
            alias=out['contrasts'][study.OOF+'_minus_'+study.BASE]
            self.assertEqual(alias['intervals']['fid']['approximate_t95'],[0,0])
            self.assertEqual(len(out['contrasts'][out['primary']]['leave_group_out']),10)


if __name__=='__main__':
    unittest.main()
