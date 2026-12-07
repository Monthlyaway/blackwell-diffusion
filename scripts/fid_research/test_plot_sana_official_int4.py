"""Synthetic sealed INT4 development study, original-wheel clocks and inherited feature controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_official_int4 as reader

prod = reader.producer
INT4,PUBLIC,HALF = prod.ARMS


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))
    return plot.digest(path)


def seal(folder,filename='verified.sha256'):
    receipt=folder/'completion.json'
    (folder/filename).write_text(f'{plot.digest(receipt)}  {plot.rel(receipt)}\n')


class ConstantGaussians:
    """All synthetic rows are identical, so their covariance is exactly zero."""
    @staticmethod
    def fid(x,y):
        return float(np.square(x[1][0]-y[1][0]).sum())


class OfficialInt4DisplayTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.out=self.root/'results/sana/official'
        self.public=self.root/'results/sana/public'
        self.exact=self.root/'results/sana/exact'
        for obj,key,val in [(plot,'ROOT',self.root),(prod,'ROOT',self.root),(prod,'OUT',self.out),
                            (prod.stock,'OUT',self.public),(prod,'EXACT',self.exact)]:
            ctx=patch.object(obj,key,val)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.rows=[dict(id=str(i),filename=f'f-{i}',seed=i+794,category=str(i%10)) for i in range(400)]
        self.scorer={'mode':'clean','device':'cuda','batch_size':8,'tf32':False}
        self.physical={INT4:prod.release.FILES[prod.release.WEIGHT][1],PUBLIC:'public-weights',HALF:'half-weights'}
        self.terms={}
        for name,score in [(INT4,9.),(PUBLIC,4.),(HALF,1.)]:
            self.terms[name]=dict(fid=score,mean_squared_distance=score,covariance_distance=0.,
                                  generated_trace=0.,reference_trace=0.,cross_root_trace=0.)

    def clock(self,folder,roles,run,seconds):
        timing=dict(run=run,warmup=3,timed=10,order=reader.timing_order(self.rows,roles),median_seconds=seconds,
                    samples={a:[dict(id=r['id'],seed=r['seed'],seconds=t) for r in self.rows[3:13]] for a,t in seconds.items()})
        return save(folder/'latency.json',timing)

    def ordinary(self,folder,run,role,arm):
        ids=np.array([r['id'] for r in self.rows])
        features={}
        for name,shift in [('reference',0.),(role,np.sqrt(self.terms[arm]['fid']))]:
            p=folder/'features'/(name+'.npz')
            p.parent.mkdir(parents=True,exist_ok=True)
            data=np.zeros((len(ids),2048),np.float32)
            data[:,0]=shift
            prov=dict(self.scorer,run=run,source=name,ordered_receipts_sha256='pixels-'+run,
                      image_hashes=[name+'-'+r['id'] for r in self.rows])
            np.savez_compressed(p,ids=ids,features=data,provenance=json.dumps(prov))
            features[name]=plot.digest(p)
        return dict(n=len(ids),run=run,scores={role:self.terms[arm]},feature_sha256=features,
                    ordered_receipts_sha256='pixels-'+run)

    def fixture(self):
        plan=dict(model='SANA-1.6B',arms=prod.ARMS,timed_arms=prod.TIMED,n=400,physical=self.physical,
                  repo=prod.release.REPO,revision=prod.release.REV,scorer=self.scorer,
                  settings=dict(resolution=1024,steps=20,guidance=4.5,batch_size=1),
                  ordered_rows_sha256=prod.study.objhash(self.rows),
                  group_assignments_sha256=prod.study.objhash(prod.study.groups(self.rows).tolist()),
                  timing_order=reader.timing_order(self.rows,prod.TIMED),
                  binding={'references_sha256':prod.study.objhash(['reference-'+r['id'] for r in self.rows])})
        panel=self.root/'results/cohort.json'
        plan.update(panel=plot.rel(panel),manifest_sha256=save(panel,self.rows))
        audit=dict(wheel=dict(extension_sha256=prod.audit.EXTENSION_SHA,package_version=prod.audit.WHEEL,
                              sm120a=dict(name='fixture.sm_120a.cubin',samples=[dict(litela=b,exit_count=1,
                              mma={'IMMA.16832.S8.S8':2}) for b in (False,True)])),
                   weights=dict(repo=prod.release.REPO,revision=prod.release.REV,active_quantized_logical=160,
                                bf16_text_kv=40,blocks=20,low_rank=32,files={prod.release.WEIGHT:{'sha256':self.physical[INT4]}}))
        plan['audit_sha256']=save(self.out/'audit.json',audit)
        plan.update(donor_completion_sha256={},donor_features={},donor_historical_latency_sha256={},donor_run={})
        for a,role,root in [(PUBLIC,PUBLIC,self.public),(HALF,'half',self.exact)]:
            folder=root/('ordinary' if a==PUBLIC else 'confirm400')
            run=save((root if a==PUBLIC else folder)/'execution.json',{'arm':a})
            ordinary=self.ordinary(folder,run,role,a)
            prior=dict(n=400,ordinary=ordinary,physical={role:self.physical[a]},scores={role:self.terms[a]},
                       deleted_fids={role:[self.terms[a]['fid']]*10})
            if a==PUBLIC:
                kernels=['gemm_w4a4_fp4_kernel<Default>']*100+['gemm_w4a4_fp4_kernel<EpilogueLiteLA>']*20
                pub_smoke=dict(status='passed',run=run,calls=20,id=self.rows[0]['id'],seed=self.rows[0]['seed'],
                               cfg_active_tokens=[2,3],rgb_min=[0]*3,rgb_max=[8]*3,
                               block_absmax=[3.]*20,prediction_absmax=[4.]*20,**prod.stock.kernel_summary(kernels))
                prior['smoke_sha256']=save(root/'smoke.json',pub_smoke)
            if a==HALF:
                plan['donor_historical_latency_sha256'][a]=self.clock(folder,['zero','half'],run,dict(zero=8.,half=9.))
                prior['rebuilt_timing']={'median_seconds':{'zero':8.,'half':9.}}
            confirmation=save(root/'confirmation.json',prior)
            plan['donor_completion_sha256'][a]=save(root/'completion.json',dict(status='measured',n=400,confirmation_sha256=confirmation))
            seal(root,'verified.sha256' if a==PUBLIC else 'completion.verified.sha256')
            plan['donor_run'][a]=run
            plan['donor_features'][a]=ordinary['feature_sha256']
        run=save(self.out/'protocol.json',plan)
        ctx=patch.object(reader,'PROTOCOL_SHA',run)
        ctx.start()
        self.addCleanup(ctx.stop)
        kernels=['gemm_w4a4_kernel<Default>']*100+['gemm_w4a4_kernel<EpilogueLiteLA>']*20
        smoke=dict(status='passed',run=run,id=self.rows[0]['id'],seed=self.rows[0]['seed'],calls=20,
                   trajectory_absmax=[1.]*20,prediction_absmax=[2.]*20,cfg_active_tokens=[1,4],
                   rgb_min=[0]*3,rgb_max=[20]*3,**prod.kernel_summary(kernels))
        smoke_sha=save(self.out/'smoke.json',smoke)
        ordinary=self.ordinary(self.out/'ordinary',run,INT4,INT4)
        seconds={INT4:1.2,PUBLIC:1.,HALF:9.}
        clock=self.clock(self.out,prod.TIMED,run,{a:seconds[a] for a in prod.TIMED})
        contrasts={}
        for a,b in [(PUBLIC,INT4),(HALF,INT4),(HALF,PUBLIC)]:
            val=self.terms[a]['fid']-self.terms[b]['fid']
            contrasts[a+'_minus_'+b]=dict(candidate=a,control=b,delta=val,se=0.,approximate_t95=[val,val],delete_group_deltas=[val]*10)
        report=dict(n=400,run=run,new_images=400,reused_images=800,smoke_sha256=smoke_sha,ordinary=ordinary,
                    scores=self.terms,physical=self.physical,interleaved_arms=prod.TIMED,historical_arm=HALF,
                    latency_sha256=clock,historical_latency_sha256=plan['donor_historical_latency_sha256'][HALF],
                    median_seconds=seconds,deleted_fids={a:[s['fid']]*10 for a,s in self.terms.items()},contrasts=contrasts)
        save(self.out/'completion.json',dict(status='measured',n=400,run=run,smoke_sha256=smoke_sha,latency_sha256=clock,
             confirmation_sha256=save(self.out/'confirmation.json',report)))
        seal(self.out)

    def collect(self):
        rows,intervals,pending=[],[],[]
        return reader.collect(plot,ConstantGaussians(),rows,intervals,pending),rows,intervals,pending

    def test_pending_seal_keeps_score_unread(self):
        save(self.out/'confirmation.json',{'status':'in progress'})
        with patch.object(prod,'smoke_digest') as smoke, patch.object(plot,'read',side_effect=AssertionError('opened unsealed score')):
            evidence,points,pairs,pending=self.collect()
        smoke.assert_not_called()
        self.assertIsNone(evidence)
        self.assertEqual((points,pairs),([],[]))
        self.assertEqual(pending[0]['missing'],[plot.rel(self.out/'verified.sha256')])
        self.assertEqual(reader.markdown(evidence),[])

    def test_passed_device_smoke_two_matched_clocks_and_paired_fid(self):
        self.fixture()
        evidence,points,pairs,pending=self.collect()
        self.assertEqual(pending,[])
        self.assertEqual([p['method'] for p in points],prod.TIMED)
        self.assertEqual([(p['fid'],p['seconds']) for p in points],[(9.,1.2),(4.,1.)])
        self.assertEqual({p['timing_sha256'] for p in points},{evidence['clock_sha256']})
        self.assertNotEqual(evidence['exact_half_clock_sha256'],evidence['clock_sha256'])
        self.assertEqual((len(pairs),pairs[0]['candidate'],pairs[0]['baseline'],pairs[0]['difference']),(1,PUBLIC,INT4,-5.))
        self.assertEqual(pairs[0]['approximate_t95'],[-5.,-5.])
        self.assertIn('S8 IMMA','\n'.join(reader.markdown(evidence)))
        json.dumps(evidence,allow_nan=False)
        import plot_deployment_summary as deployment
        deployment.draw(points,self.root,plot.STYLE,paired=pairs)
        self.assertNotIn(HALF,(self.root/'fid_latency_main.csv').read_text())
        plot.render(points,pairs,self.root)
        self.assertEqual((self.root/'fid_latency.pdf').read_bytes()[:5],b'%PDF-')

    def test_failed_smoke_has_no_published_rows(self):
        self.fixture()
        path=self.out/'smoke.json'
        save(path,dict(plot.read(path),status='failed'))
        with self.assertRaisesRegex(ValueError,'smoke'):
            self.collect()

    def test_missing_s8_disassembly_fails_even_with_valid_smoke(self):
        self.fixture()
        plan=plot.read(self.out/'protocol.json')
        path=self.out/'audit.json'
        audit=plot.read(path)
        del audit['wheel']['sm120a']['samples'][0]['mma']['IMMA.16832.S8.S8']
        plan['audit_sha256']=save(path,audit)
        with self.assertRaisesRegex(ValueError,'S8 IMMA'):
            reader.check_audit(plot,self.out,plan)

    def test_resealed_wrong_clock_session(self):
        self.fixture()
        path=self.out/'latency.json'
        sha=save(path,dict(plot.read(path),run='another native process'))
        score=self.out/'confirmation.json'
        conf=save(score,dict(plot.read(score),latency_sha256=sha))
        path=self.out/'completion.json'
        save(path,dict(plot.read(path),latency_sha256=sha,confirmation_sha256=conf))
        seal(self.out)
        with self.assertRaisesRegex(ValueError,'timing'):
            self.collect()

    def test_changed_donor_bank_rejected(self):
        self.fixture()
        with (self.public/'ordinary/features'/(PUBLIC+'.npz')).open('ab') as file:
            file.write(b'changed')
        with self.assertRaisesRegex(ValueError,'Feature checksum'):
            self.collect()

    def test_reversed_primary_after_resealing(self):
        self.fixture()
        path=self.out/'confirmation.json'
        score=plot.read(path)
        score['contrasts'][PUBLIC+'_minus_'+INT4].update(candidate=INT4,control=PUBLIC)
        end=self.out/'completion.json'
        save(end,dict(plot.read(end),confirmation_sha256=save(path,score)))
        seal(self.out)
        with self.assertRaisesRegex(ValueError,'Reversed'):
            self.collect()


if __name__=='__main__':
    unittest.main()
