"""Exercise both gated FID400 protocols with synthetic features, receipts and interleaved latency samples."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_gated400 as gated
from pixart_last_step_paired2000 import paired_estimates


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))
    return plot.digest(path)


def bank(path,rows,data,key,run,rr,images):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,ids=[r['id'] for r in rows],x=data,meta=json.dumps(dict(source=key,run=run,ordered_receipts_sha256=rr,image_hashes=images,mode='clean')))
    return plot.digest(path)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return z['ids'],z['x'],json.loads(str(z['meta']))


class Gated400Test(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        base=Path(self.ctx.enter_context(TemporaryDirectory()))
        self.results=base/'results'
        self.pix=self.results/'pixart'
        self.ctx.enter_context(patch.object(plot,'RESULTS',self.results))
        self.ctx.enter_context(patch.object(plot,'rel',lambda path:str(Path(path).relative_to(base))))
        self.ctx.enter_context(patch.object(plot,'feature_data',side_effect=load))
        self.rows=[dict(id=f'id{i}',filename=str(i),category=str(i%10),seed=7+i) for i in range(400)]
        self.labels=gated.groups(self.rows)
        self.ref=[]
        for r in self.rows:
            f=base/'references'/(r['filename']+'.jpg')
            self.ref.append(save(f,{'reference':r['id']}))
            r['reference_image']=str(f)
        self.base_spec=dict(ordered_ids_sha256=plot.compact_hash([r['id'] for r in self.rows]),
                            delete_labels_sha256=plot.compact_hash(self.labels.tolist()),scoring=dict(mode='clean'))
        rng=np.random.default_rng(993)
        self.x={k:rng.normal(size=(400,3)) for k in ('svd32','tied','fid','kid','constrained','reference')}
        self.metrics=SimpleNamespace(values={},fid=lambda a,b:plot.fid_terms(a[1],b[1])['fid'])
        self.timed={}
        self.blobs={}

    def timing(self,root,arms,run,offset):
        order={}
        for name,part in [('warmup',self.rows[:3]),('timed',self.rows[3:13])]:
            order.update(gated.orders([dict(r,category='timing') for r in part],arms,'latency/'+name))
        med={k:float(i+offset) for i,k in enumerate(arms)}
        times={k:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in self.rows[3:13]] for k,v in med.items()}
        return save(root/'latency.json',dict(run=run,warmup=3,timed=10,samples=times,order=order,median_seconds=med))

    def setup_tied(self,passed):
        root=self.pix/gated.TIED
        ms=save(root/'manifest.json',self.rows)
        ids=dict(svd32='base',tied='new',raw='base')
        roles=dict(svd32='svd32',tied='tied',raw='svd32')
        values=dict(svd32=40.,raw=40.,tied=39. if passed else 40.1)
        fits,ck,design={},{},{}
        for k in ('raw','tied'):
            folder=self.pix/('fullpanel_scale_fid400_v1' if k=='raw' else 'tied_scale_fid400_v1')
            design[k]=save(folder/'design.json',{'role':k})
            ck[k]=save(folder/'frozen_scales.safetensors',{'weight':ids[k]})
            trials=[dict(fraction=0,weight='base',fid=90.),dict(fraction=1,weight='new',fid=89. if k=='tied' else 91.)]
            attr='frozen_sha256' if k=='tied' else 'checkpoint_sha256'
            fits[k]=save(folder/'fit_selection.json',dict(fit_count=400,training=trials,fit_winner_index=int(k=='tied'),design_sha256=design[k],**{attr:ck[k]}))
        rs=save(self.pix/'fullpanel_scale_fid400_v1/selection.json',{'development':True})
        ds=save(self.pix/'tied_scale_fid400_v1/comparison160.json',dict(n=160,status='measured',selection_sha256=fits['tied'],raw_selection_sha256=rs,weights=ids,
            scores={k:{'fid':v} for k,v in values.items()}))
        impl=save(root/'implementation.json',{})
        proto=save(root/'protocol.json',dict(design=dict(**self.base_spec,manifest_sha256=ms,budgets=[0,1],fit_protocol_sha256=design,
                                                       original_scale_sha256='base',native_state_fingerprint='state')))
        ss=save(root/'selection.json',dict(protocol_sha256=proto,implementation_sha256=impl,comparison160_sha256=ds,
            role_to_arm=roles,weights=ids,gate_passed=passed,development_fid=values,checkpoint_sha256=ck,fit_sha256=fits))
        common=dict(protocol_sha256=proto,selection_sha256=ss,role_to_arm=roles)
        if not passed:
            save(root/'completion.json',dict(**common,status='skipped_development_gate',ordinary_images=0,development_fid=values))
            return
        arms=['svd32','tied']
        order=gated.orders(self.rows,arms,'tied-scale/generation')
        order_sha=save(root/'generation_order.json',order)
        run=save(root/'execution.json',dict(selection_sha256=ss,protocol_sha256=proto,implementation_sha256=impl,native_state='state',gpu='5090',
                 reference_rows_sha256=plot.compact_hash(self.ref),order_sha256=order_sha))
        tp=self.timing(root,arms,run,1)
        train=self.rows[:2]
        save(self.pix/'fullpanel_up_fid400_v1/fit_manifest.json',train)
        eq=save(root/'equivalence/tied/deployment_equivalence.json',dict(run=run,checked=[r['id'] for r in train],exact=['native FF','latent','decoded','RGB']))
        hashes={k:[save(root/'ordinary'/k/(r['filename']+'.png'),dict(id=r['id'],arm=k)) for r in self.rows] for k in arms}
        rr=plot.compact_hash([save(root/'rows'/(r['filename']+'.json'),dict(run=run,id=r['id'],seed=r['seed'],order=order[r['id']],sha256={k:hashes[k][i] for k in arms})) for i,r in enumerate(self.rows)])
        feat={k:bank(root/'features'/(k+'.npz'),self.rows,self.x[k],k,run,rr,self.ref if k=='reference' else hashes[k]) for k in ['reference',*arms]}
        contrasts={a+'_minus_'+b:paired_estimates(self.x[roles[a]],self.x[roles[b]],self.x['reference'],self.labels) for a,b in
                   [('tied','svd32'),('tied','raw'),('raw','svd32')]}
        fid=save(root/'fid.json',dict(run=run,count=400,primary='tied_minus_svd32',role_to_arm=roles,physical_fid={k:plot.fid_terms(self.x[k],self.x['reference']) for k in arms},
                 ordered_receipts_sha256=rr,feature_sha256=feat,contrasts=contrasts))
        save(root/'completion.json',dict(**common,status='measured',n=400,ordinary_images=800,unique_arms=2,run=run,fid_sha256=fid,
                                         latency_sha256=tp,equivalence=dict(tied=eq)))

    def setup_local(self,passed):
        root=self.pix/gated.LOCAL
        replay=root.parent/'image_replay'
        peer=self.pix/gated.PEER
        ms=save(peer/'manifest.json',self.rows)
        pp=save(peer/'protocol.json',dict(design=dict(**self.base_spec,manifest_sha256=ms)))
        rd=save(replay/'design.json',{})
        ck=save(root.parent/'frozen_up.safetensors',{'physical':'new'})
        save(root.parent/'diagnostic.json',dict(checkpoint_sha256=ck,selected_up_sha256='chosen'))
        rule=save(root/'protocol.json',dict(design=dict(parent_protocol_sha256=pp,replay_design_sha256=rd,checkpoint_sha256=ck,selected_sha256='chosen',
            manifest_sha256=ms,scoring=self.base_spec['scoring'])))
        dev=-.1 if passed else 0.
        rh=save(replay/'scores.json',dict(design_sha256=rd,fit=dict(count=400,fixed_real=dict(fid=dict(delta=-.05))),
                                          development=dict(count=160,matched=dict(fid=dict(delta=dev)))))
        common=dict(fixed_real_training_delta=-.05,matched_development_delta=dev,replay_sha256=rh,protocol_sha256=rule)
        if not passed:
            save(root/'completion.json',dict(**common,status='not_advanced',new_images=0))
            return
        roles={k:k for k in ('svd32','fid','kid')}
        prun=save(peer/'execution.json',dict(ordered_reference_sha256=plot.compact_hash(self.ref)))
        save(peer/'selection.json',dict(roles=roles))
        hashes={k:[save(peer/'ordinary'/k/(r['filename']+'.png'),dict(id=r['id'],arm=k)) for r in self.rows] for k in roles}
        pr=plot.compact_hash([save(peer/'rows'/(r['filename']+'.json'),dict(id=r['id'],seed=r['seed'],run=prun,
            image_hashes={'ordinary/'+k:hashes[k][i] for k in roles})) for i,r in enumerate(self.rows)])
        paths={k:'ordinary/'+k for k in roles}
        paths['reference']='reference'
        feat={v:bank(peer/'features'/(v+'.npz'),self.rows,self.x[k],v,prun,pr,self.ref if k=='reference' else hashes[k]) for k,v in paths.items()}
        q=save(peer/'fid.json',dict(run=prun,ordered_receipts_sha256=pr,feature_sha256=feat,role_to_arm=roles,
            physical_fid={'ordinary/'+k:plot.fid_terms(self.x[k],self.x['reference']) for k in roles}))
        pt=self.timing(peer,list(roles),prun,10)
        pc=save(peer/'completion.json',dict(status='measured',run=prun,fid_sha256=q,latency_sha256=pt))
        run=save(root/'execution.json',dict(**common,parent_run=prun,parent_completion_sha256=pc,gpu='5090'))
        images=[save(root/'ordinary_last_step'/(r['filename']+'.png'),dict(id=r['id'],arm='constrained')) for r in self.rows]
        rr=plot.compact_hash([save(root/'rows'/(r['filename']+'.json'),dict(id=r['id'],seed=r['seed'],run=run,png_sha256=images[i],
                                      same_trajectory_replay_checked=i<2)) for i,r in enumerate(self.rows)])
        feat=bank(root/'features.npz',self.rows,self.x['constrained'],'constrained',run,rr,images)
        score=save(root/'fid.json',dict(n=400,run=run,candidate=plot.fid_terms(self.x['constrained'],self.x['reference']),feature_sha256=feat,
            contrasts={k:paired_estimates(self.x['constrained'],self.x[k],self.x['reference'],self.labels) for k in roles}))
        lt=self.timing(root,['svd32','constrained'],run,20)
        save(root/'completion.json',dict(**common,status='measured',new_images=400,run=run,fid_sha256=score,latency_sha256=lt))

    def collect(self):
        output=[[],[],[],[]]
        gated.collect(plot,self.metrics,*output)
        return output

    def test_pending_and_skips(self):
        rows,pairs,pending,skipped=self.collect()
        self.assertEqual((len(rows),len(pairs),len(pending),len(skipped)),(0,0,2,0))
        self.setup_tied(False)
        self.setup_local(False)
        rows,pairs,pending,skipped=self.collect()
        self.assertEqual((len(rows),len(pairs),len(pending),len(skipped)),(0,0,0,2))
        self.assertEqual({v['status'] for v in skipped},{'skipped'})
        bad=self.pix/gated.LOCAL/'completion.json'
        data=plot.read(bad)
        data['new_images']=1
        save(bad,data)
        with self.assertRaisesRegex(ValueError,'skipped constrained'):
            self.collect()

    def test_measured_alias_and_independent_timing(self):
        self.setup_tied(True)
        self.setup_local(True)
        rows,pairs,pending,skipped=self.collect()
        self.assertEqual((len(rows),len(pairs),len(pending),len(skipped)),(6,6,0,0))
        with TemporaryDirectory() as tmp:
            plot.render(rows,pairs,Path(tmp))
            self.assertGreater((Path(tmp)/'fid_latency.pdf').stat().st_size,1000)
        raw=next(x for x in pairs if x['contrast']=='raw_minus_svd32')
        self.assertEqual(raw['approximate_t95'],[0.,0.])
        local={r['method']:r for r in rows if r['protocol']==gated.LOCAL_PANEL}
        self.assertEqual(local['svd32']['seconds'],20.)
        self.assertEqual(local['fid']['seconds'],11.)
        self.assertEqual(local['constrained']['timing_sha256'],local['svd32']['timing_sha256'])
        self.assertNotEqual(local['fid']['timing_sha256'],local['svd32']['timing_sha256'])
        root=self.pix/gated.TIED
        data=plot.read(root/'fid.json')
        data['contrasts']['tied_minus_svd32']['intervals']['fid']['approximate_t95'][0]+=.2
        marker=plot.read(root/'completion.json')
        marker['fid_sha256']=save(root/'fid.json',data)
        save(root/'completion.json',marker)
        with self.assertRaisesRegex(ValueError,'paired FID400 interval'):
            self.collect()


if __name__=='__main__':
    unittest.main()
