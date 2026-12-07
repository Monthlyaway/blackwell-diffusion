"""Verify passive observation against untouched CPU scheduler calls and exact algebraic responses."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from PIL import Image
import torch

import pixart_secant_trajectory as obs


class Scheduler:
    def __init__(self):
        self.calls=[]
    def step(self,model_output,timestep,sample,*,return_dict=False):
        self.calls.append((int(timestep),return_dict))
        return (sample + model_output,)


class Deployment:
    def __init__(self):
        self.native=SimpleNamespace(scheduler=Scheduler())
        self.current=None
        self.last=None
        self.next=[]
        self.image_calls=0
    def image(self,arm,row):
        assert self.current==arm
        self.image_calls+=1
        x=torch.arange(4*12*12,dtype=torch.float32).reshape(1,4,12,12).bfloat16()*.125
        self.next=[]
        for j in range(obs.STEPS):
            m=torch.full_like(x,(row['seed']+1)*(obs.PROBES.index(arm)+1)*.25)
            x,=self.native.scheduler.step(m,torch.tensor(obs.STEPS-j),x,return_dict=False)
            self.next.append(x.clone())
        self.last=Image.fromarray(x[0,:3].permute(1,2,0).float().clamp(0,255).byte().numpy())
        return self.last


class PassiveTests(unittest.TestCase):
    def test_observation_keeps_original_trajectory_and_resumes(self):
        with ExitStack() as ctx:
            root=Path(ctx.enter_context(TemporaryDirectory()))
            out,sec=root/'obs',root/'sec'
            folder=sec/'fit'
            ctx.enter_context(patch.multiple(obs,OUT=out,SEC=sec))
            obs.record(out/'design.json',{})
            rows=[dict(id=f'i{i}',filename=str(i),seed=i,prompt=f'p{i}') for i in range(2)]
            arms=list(obs.PROBES)
            points={a:[.375+i*.05,.5] for i,a in enumerate(arms)}
            hashes={a:str(i) for i,a in enumerate(arms)}
            obs.record(folder/'execution.json',dict(fixed_down=True,manifest='rows',physical=hashes,arms=arms))
            run=obs.digest(folder/'execution.json')
            spec=dict(physical_points=points,center=[.5,.5],fit='rows')
            ctx.enter_context(patch.object(obs,'prepare',return_value=(spec,rows)))
            ref,observed=Deployment(),Deployment()
            with obs.capture_secant_trajectories(observed,folder,run,hashes,arms):
                for r in rows:
                    image_hashes={}
                    for a in arms:
                        ref.current=observed.current=a
                        expected=ref.image(a,r)
                        actual=observed.image(a,r)
                        self.assertIs(actual,observed.last)
                        self.assertEqual(actual.tobytes(),expected.tobytes())
                        self.assertEqual(ref.native.scheduler.calls,observed.native.scheduler.calls)
                        self.assertTrue(all(torch.equal(x,y) for x,y in zip(ref.next,observed.next)))
                        path=folder/'images'/a/(r['filename']+'.png')
                        path.parent.mkdir(parents=True,exist_ok=True)
                        actual.save(path)
                        image_hashes[a]=obs.digest(path)
                        meta,x,t=obs.check_trace(out/'captures'/a/(r['filename']+'.npz'),obs.identity(r,a,run,hashes,points),expected)
                        self.assertEqual(meta['latent_dtype'],'torch.bfloat16')
                        np.testing.assert_array_equal(x,torch.stack([v[0,:,::4,::4] for v in ref.next]).float().numpy())
                        self.assertEqual(t.tolist(),list(range(obs.STEPS,0,-1)))
                    obs.record(folder/'rows'/(r['filename']+'.json'),dict(run=run,id=r['id'],seed=r['seed'],order=arms,images=image_hashes))
            self.assertEqual(observed.native.scheduler.step.__func__,Scheduler.step)
            self.assertEqual(observed.image.__func__,Deployment.image)
            receipt=obs.digest(out/'capture.json')
            with obs.capture_secant_trajectories(observed,folder,run,hashes,arms):
                pass
            self.assertEqual(observed.image_calls,8)
            self.assertEqual(obs.digest(out/'capture.json'),receipt)
            (folder/'images'/arms[0]/'0.png').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'PNG hash'):
                with obs.capture_secant_trajectories(observed,folder,run,hashes,arms):
                    pass

    def test_retry_rejects_actual_latent_difference_even_for_identical_rgb(self):
        path=Path(self.enterContext(TemporaryDirectory()))/'trace.npz'
        x=np.zeros((obs.STEPS,4,2,2),dtype=np.float32)
        t=np.arange(obs.STEPS,0,-1)
        image=Image.new('RGB',(4,4))
        obs.publish(path,{'arm':'k'},x,t,[1,4,8,8],'torch.float32',image)
        obs.publish(path,{'arm':'k'},x,t,[1,4,8,8],'torch.float32',image)
        with self.assertRaisesRegex(ValueError,'Retry differs'):
            obs.publish(path,{'arm':'k'},x+1,t,[1,4,8,8],'torch.float32',image)

    def test_linear_and_even_responses(self):
        n=6
        x=np.arange(1,1+n*4,dtype=float).reshape(n,4)
        v=np.arange(1,1+n,dtype=float)[:,None]*np.ones((1,4))
        h=obs.H
        pure=obs.geometry(x-h*v,x,x+h*v,h)
        self.assertEqual(pure['pooled_even_over_odd'],0.)
        q=.5*v/h
        curved=obs.geometry(x-h*v+h*h*q,x,x+h*v+h*h*q,h)
        np.testing.assert_allclose(curved['per_prompt']['even_over_odd'],.5)
        self.assertAlmostEqual(curved['pooled_even_over_odd'],.5)
        np.testing.assert_allclose(curved['per_prompt']['slope_l2'],np.linalg.norm(v,axis=1))
        flat=obs.geometry(x,x,x,h)
        self.assertIsNone(flat['pooled_even_over_odd'])
        self.assertIsNone(obs.associations(flat['per_prompt']['even_over_odd'],range(n))['rho'])

    def test_fid_projection_and_deletion_for_translation(self):
        # Common feature translation gives an exactly quadratic FID along the chord.
        # A symmetric chord around its center has no projected-versus-scalar gap.
        rng=np.random.default_rng(17)
        x=rng.normal(size=(9,6))
        ref=rng.normal(size=(14,6))
        d=rng.normal(size=(1,6))
        h=obs.H
        for keep in (slice(None),np.arange(len(x))!=3):
            c=x[keep]
            gap=obs.fid_gap(c,c-h*d,c+h*d,ref,h)
            self.assertAlmostEqual(gap['gap'],0.,places=10)
            self.assertAlmostEqual(sum(gap['projected_rows']),gap['true'],places=10)
            # Equal shifts on both physical endpoints make the center off their chord.
            q=d*2
            shifted=obs.fid_gap(c,c-h*d+h*h*q,c+h*d+h*h*q,ref,h)
            self.assertAlmostEqual(shifted['gap'],2*h*h*float((q*d).sum()),places=10)

    def test_analyze_authenticates_joint_latent_feature_and_ste_banks(self):
        with ExitStack() as ctx:
            root=Path(ctx.enter_context(TemporaryDirectory()))
            out,train,sec=(root/k for k in ('out','train','sec'))
            ctx.enter_context(patch.multiple(obs,OUT=out,TRAIN=train,SEC=sec))
            axes=list(obs.PROBES)
            rows=[dict(id=f'r{i}',filename=str(i),prompt=f'p{i}',seed=i) for i in range(5)]
            hashes={a:str(i) for i,a in enumerate(axes)}
            points={a:[float(i),.5] for i,a in enumerate(axes)}
            obs.record(out/'design.json',{})
            obs.record(train/'protocol.json',{})
            des=dict(physical_points=points,center=[.5,.5],fit='test',parent=obs.digest(train/'protocol.json'),sampled_steps=[1,5,10,15,20])
            ctx.enter_context(patch.object(obs,'prepare',return_value=(des,rows)))
            folder=sec/'fit'
            peer=train/'fit'
            obs.record(folder/'execution.json',dict(fixed_down=True,manifest='test',physical=hashes,arms=axes,embeddings='embed',parent_impl='implementation',scorer={}))
            obs.record(peer/'execution.json',dict(rows=[r['id'] for r in rows],gains=des['center'],embeddings='embed',impl='implementation'))
            run=obs.digest(folder/'execution.json')
            center_run=obs.digest(peer/'execution.json')
            rng=np.random.default_rng(274)
            x=rng.normal(size=(len(rows),2048)).astype(np.float32)
            real=rng.normal(size=(10,2048)).astype(np.float32)
            ctx.enter_context(patch.object(obs,'training_reference',return_value=real))
            _,cot=obs.fid_cotangent(x,real)
            sha=lambda v:obs.sha_tensor(torch.from_numpy(v))
            deploy=Deployment()
            rgb,gradh=[],[]
            with obs.capture_secant_trajectories(deploy,folder,run,hashes,axes):
                for i,r in enumerate(rows):
                    pngs={}
                    for a in axes:
                        deploy.current=a
                        im=deploy.image(a,r)
                        path=folder/'images'/a/(r['filename']+'.png')
                        path.parent.mkdir(parents=True,exist_ok=True)
                        im.save(path)
                        pngs[a]=obs.digest(path)
                    obs.record(folder/'rows'/(r['filename']+'.json'),dict(run=run,id=r['id'],seed=r['seed'],order=axes,images=pngs))
                    decoded=torch.zeros(1,3,12,12)
                    image=peer/'images'/(r['filename']+'.png')
                    image.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(obs.decoded_rgb_uint8(decoded)[0]).save(image)
                    rgb.append(obs.digest(image))
                    origin=[torch.full((1,4,12,12),float(j+1)).bfloat16() for j in range(obs.STEPS)]
                    path=peer/'captures'/(r['filename']+'.pt')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    torch.save(dict(decoded=decoded,x0=origin[-1],timesteps=torch.arange(obs.STEPS,0,-1),steps=[{'next':v} for v in origin]),path)
                    entry=dict(run=center_run,id=r['id'],seed=r['seed'],trace=obs.digest(path),png=rgb[-1])
                    obs.record(peer/'rows'/(r['filename']+'.json'),entry)
                    grad=peer/'gradients'/(r['filename']+'.json')
                    obs.record(grad,dict(**entry,feature=sha(x[i]),cotangent=sha(cot[i]),full=[float(i),float(-i)]))
                    gradh.append(obs.digest(grad))
            def archive(path,data,provenance):
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez(path,ids=[r['id'] for r in rows],features=data,provenance=json.dumps(provenance))
                return obs.digest(path)
            ctr=dict(source='fixed-order native PixArt center',protocol=des['parent'],gains=des['center'],image_hashes=rgb)
            obs.record(train/'fit_center_features.json',dict(source=ctr,archive_sha256=archive(train/'fit_center_features.npz',x,ctr)))
            obs.record(peer/'completion.json',dict(run=center_run,features=sha(x),per_row_receipts=obs.objhash(gradh),full_gradient=[10.,-10.]))
            receipts=obs.read(out/'capture.json')['ordered_physical_receipts']
            features,mat_hash,archives={},{},{}
            for a in axes:
                features[a]=x+rng.normal(0,.1,x.shape).astype(np.float32)
                png=[obs.digest(folder/'images'/a/(r['filename']+'.png')) for r in rows]
                archives[a]=archive(folder/'features'/(a+'.npz'),features[a],dict(run=run,source=a,physical_sha256=hashes[a],ordered_receipts_sha256=receipts,image_hashes=png))
                mat_hash[a]=sha(features[a])
            gaps=[obs.fid_gap(x,features[m],features[p],real,obs.H) for m,p in (axes[:2],axes[2:])]
            obs.record(folder/'completion.json',dict(run=run,physical=hashes,ordered_receipts_sha256=receipts,fit_manifest='test',
                center_features=sha(x),endpoint_features=mat_hash,endpoint_archives=archives,real_features=sha(real),cotangent_sha256=sha(cot),
                fid_secant={'components':[g['true'] for g in gaps]},projected_feature_secant={'components':[g['projected'] for g in gaps]}))
            obs.analyze()
            result=obs.read(out/'result.json')
            self.assertEqual(result['n'],len(rows))
            self.assertTrue(result['recomputed_secant_cotangent_hash_exact'])
            self.assertTrue(all(result['recomputed_ste_cotangent_rows_hash_exact']))
            for axis,s in result['axes'].items():
                j='kv'.index(axis)
                self.assertEqual(len(s['trajectory']),obs.STEPS)
                self.assertAlmostEqual(s['fid']['true']-s['ste_component'],s['fid']['gap']+s['projected_minus_ste'])
                self.assertAlmostEqual(s['fid']['true'],gaps[j]['true'])
                self.assertEqual(len(s['fid_gap_delete_pseudovalues']),len(rows))


if __name__=='__main__':
    unittest.main()
