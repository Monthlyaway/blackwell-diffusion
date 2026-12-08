import csv
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_common_native_final as common
import plot_fid_latency as plot
import plot_flux_context_final5000 as reader
import plot_flux_terminal_final5000 as terminal
from search_flux_gains import save
import test_plot_common_native_final as samples
import verify_deployment_table as verifier


class ConditionalT5Plot(unittest.TestCase):
    def setUp(self):
        self.s = ExitStack()
        self.addCleanup(self.s.close)
        self.tmp = Path(self.s.enter_context(TemporaryDirectory()))
        self.results = self.tmp/'results'
        self.root = self.results/'flux/context_gain_final5000_v1'
        self.root.mkdir(parents=True)
        self.parent = self.root.parent/'context_gain_confirm2000_v1/verified.sha256'
        self.parent.parent.mkdir()
        self.parent.write_text('parent')
        self.s.enter_context(patch.object(plot,'ROOT',self.tmp))
        self.s.enter_context(patch.object(plot,'RESULTS',self.results))
        self.s.enter_context(patch.object(verifier,'ROOT',self.tmp))
        verifier.checked_path.cache_clear()
        self.addCleanup(verifier.checked_path.cache_clear)
        self.gate = self.s.enter_context(patch.object(reader,'verified_gate'))
        self.quality = self.s.enter_context(patch.object(reader,'verified_quality'))

    def put(self,k,data):
        p=self.root/k
        save(p,data)
        return plot.digest(p)

    def seal(self,names):
        (self.root/'verified.sha256').write_text(''.join(plot.digest(self.root/k)+'  '+k+'\n' for k in names))

    def collect(self):
        points,terms,pending,closed=[],[],[],[]
        reader.collect(plot,points,terms,pending,closed)
        return points,terms,pending,closed

    def test_pending_never_opens_future_scores_and_prior_missing_rejects_published(self):
        self.put('confirmation.json',{'partial':True})
        self.parent.unlink()
        with patch.object(plot,'read',side_effect=AssertionError('read pending data')):
            points,terms,pending,closed=self.collect()
        self.assertEqual((points,terms,closed),([],[],[]))
        self.assertIn(plot.rel(self.parent),pending[0]['missing'])
        self.gate.assert_not_called()
        (self.root/'verified.sha256').write_text('published')
        with self.assertRaises(ValueError):
            self.collect()

    def test_verified_closed_no_final_point(self):
        for k in reader.CLOSED:
            self.put(k,{})
        sel=self.put('decision.json',dict(advance_final5000=False,parent_seal=plot.digest(self.parent),fid2000={'adaptive':18}))
        self.put('completion.json',dict(status='closed',decision=sel,n=0,new_quality_images=0,new_timing_calls=0))
        self.seal(reader.CLOSED)
        points,terms,pending,closed=self.collect()
        self.assertEqual((points,terms,pending),([],[],[]))
        self.assertEqual(closed[0]['status'],'closed')
        self.quality.assert_not_called()

    def measured(self):
        # All 5000 synthetic examples in an arm have the same feature vector. Its exact Gaussian
        # FID is the squared distance of the first vectors. Keep the real compressed-bank validator.
        manifest=self.results/'fid_protocol/final5000.json'
        rows=[dict(id=str(i),category=str(i%10)) for i in range(5000)]
        save(manifest,rows)
        ids=np.array([r['id'] for r in rows])
        sources={}
        stats={'scores':{},'deleted_scores':[],'paired':{}}
        for i,a in enumerate(('reference',*reader.DISPLAY)):
            x=np.zeros((5000,2048),dtype=np.float32)
            x[:,0]=i
            path=self.root/(a+'.npz')
            meta=dict(mode='clean',device='cuda',batch_size=8,tf32=False,extractor_sha256='fixture',image_hashes=['h']*5000)
            np.savez_compressed(path,ids=ids,features=x,provenance=json.dumps(meta))
            sources[a]=dict(path=plot.rel(path),sha256=plot.digest(path))
            if a!='reference':
                stats['scores'][a]={'fid':float(i*i)}
        self.s.enter_context(patch.object(verifier,'gaussian_fid',side_effect=lambda a,b:float(((a[0]-b[0])**2).sum())))
        stats['deleted_scores']=[stats['scores']]*10
        for a in reader.final.prior.STATIC:
            d=stats['scores']['adaptive']['fid']-stats['scores'][a]['fid']
            stats['paired']['adaptive_minus_'+a]=dict(candidate='adaptive',control=a,delta=d,se=0.,delete_group_deltas=[d]*10,approximate_t95=[d,d])
        for k in reader.MEASURED:
            self.put(k,{})
        sel=self.put('decision.json',dict(advance_final5000=True,fid2000={'adaptive':16},parent_seal=plot.digest(self.parent)))
        run=self.put('execution.json',{'model':'fixture'})
        sample=dict(n=5000,high_gain_count=2500,sources=sources,run=run)
        extract=self.put('extraction.json',sample)
        self.quality.return_value=(rows,dict(fresh=['adaptive','challenger']),sample,'canonical')
        clocks={a:[dict(id=str(j),seed=j,seconds=1.+.01*j+i) for j in range(10)] for i,a in enumerate(reader.DISPLAY)}
        timing=self.put('latency.json',dict(samples=clocks))
        official=self.tmp/'donor/latency.json'
        save(official,dict(raw={'baseline':{'samples':clocks['official']}}))
        release=dict(timing_source=plot.rel(official),timing_sha256=plot.digest(official),timing_arm='baseline')
        save(self.root.parent/'unified_native_final5000_v1/completion.json',{'roles':{'official':release}})
        score=dict(n=5000,decision=sel,run=run,manifest=plot.digest(manifest),high_gain_count=2500,sources=sources,
                   statistics=stats,latency=timing,extraction=extract,groups=reader.final.terminal.objhash(reader.final.terminal.groups(rows).tolist()),
                   new_native_images=10000,new_warmup_calls=9,new_timed_calls=30)
        conf=self.put('confirmation.json',score)
        # Construct exactly the producer's four-arm index and independently verify its bindings in the reader.
        with patch.object(reader.final,'OUT',self.root),patch.object(reader.final,'ROOT',self.tmp),patch.object(
                reader.final,'rel',plot.rel),patch.object(reader.final.common,'MANIFEST',manifest),patch.object(
                reader.final.terminal,'DONOR',self.root.parent/'unified_native_final5000_v1'):
            reader.final.index(score)
        done=dict(n=5000,status='measured',new_quality_images=10000,new_timing_calls=39,decision=sel,
                  confirmation=conf,deployment_sources=plot.digest(self.root/'deployment_sources.csv'))
        self.put('completion.json',done)
        self.seal(reader.MEASURED)
        return done

    def test_measured_uses_real_feature_clock_bindings_and_rejects_rerouted_archive(self):
        done=self.measured()
        pts,paired,pending,rejected=self.collect()
        self.assertEqual((pending,rejected),([],[]))
        self.assertEqual({r['method'] for r in pts},set(reader.DISPLAY))
        self.assertEqual(len({r['timing_source'] for r in pts}),2)
        self.assertEqual({r['baseline'] for r in paired},{'unit','official','challenger'})
        file=self.root/'deployment_sources.csv'
        with file.open() as stream:
            data=list(csv.DictReader(stream))
        first=next(r for r in data if r['method']=='adaptive')
        other=next(r for r in data if r['method']=='challenger')
        first.update({k:other[k] for k in ('generated','generated_sha256')})
        with file.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(first))
            writer.writeheader()
            writer.writerows(data)
        self.put('completion.json',{**done,'deployment_sources':plot.digest(file)})
        self.seal(reader.MEASURED)
        with self.assertRaises(ValueError):
            self.collect()


class CanonicalT5Plot(unittest.TestCase):
    def test_both_native_trials_keep_separate_clocks_and_all_real_sources(self):
        f=samples.CommonNative()
        f.setUp()
        self.addCleanup(f.doCleanups)
        prior={m:f.normalized(m,'measured') for m in common.STEPS}
        rows=[]
        markers=common.collect(plot,f.fid,rows)
        canon=f.pixart(rows)
        canonical_hash=common.matrix_sha(f.arrays[canon])
        controls=prior['flux']['roles']
        terms=[]
        for protocol,method,baselines in ((terminal.PANEL,'terminal',['static','unit','official']),
                                          (reader.PANEL,'adaptive',['challenger','unit','official'])):
            clock=f.js('flux/'+protocol+'/clock.json',dict(session=protocol))
            score=f.js('flux/'+protocol+'/score.json',dict(panel=protocol))
            measured={}
            for i,a in enumerate([method,*baselines],3):
                if a=='unit':
                    role=controls['custom_unit']
                elif a=='official':
                    role=controls['official']
                else:
                    role=f.role(f.results/'flux'/protocol,a,i,canon)
                r=f.row('flux',a,role,protocol)
                # T5 takes the released clock from common controls, but its unit gets a fresh clock.
                if protocol!=reader.PANEL or a!='official':
                    r.update(timing_source=plot.rel(clock),timing_sha256=plot.digest(clock))
                r.update(score_source=plot.rel(score),score_sha256=plot.digest(score),
                         parameters_json=json.dumps(dict(physical='fixture-'+a,reference_array_sha256=canonical_hash)))
                rows.append(r)
                measured[a]=f.fid.fid((None,f.arrays[f.root/r['feature_path']]),(None,f.arrays[canon]))
            for a in baselines:
                d=measured[method]-measured[a]
                terms.append(dict(model='flux',protocol=protocol,contrast=method+'_minus_'+a,candidate=method,baseline=a,
                     primary=a==baselines[0],difference=d,approximate_t95=[d-.1,d+.1],source_sha256=plot.digest(score)))
        self.assertTrue(f.publish(rows,markers,paired=terms))
        out=f.output/'common_final5000'
        sources=plot.read(out/'sources.json')
        self.assertEqual(len(sources['flux_terminal5000_paired']),3)
        self.assertEqual(len(sources['flux_schnell_context5000_paired']),3)
        self.assertTrue(all(d['reference']=='same_array' for d in sources['flux_schnell_context5000_paired']))
        for row in rows:
            k='/'.join([row['model'],row['protocol'],row['method']])
            self.assertIn(k,sources['points'])
            self.assertAlmostEqual(sources['points'][k]['common_reference_fid'],
                f.fid.fid((None,f.arrays[f.root/row['feature_path']]),(None,f.arrays[canon])))
        with (out/'fid_latency_main.csv').open() as stream:
            display=[r for r in csv.DictReader(stream) if r['model']=='flux']
        methods={r['method'] for r in display}
        self.assertTrue({terminal.PANEL+'/terminal',reader.PANEL+'/adaptive'} <= methods)
        shared=[r for r in display if r['feature_sha256']==controls['custom_unit']['feature_sha256']]
        self.assertEqual(len(shared),3)
        self.assertEqual(len({r['common_timing_session'] for r in shared}),3)
        self.assertEqual(len({r['timing_source'] for r in shared}),3)
        # The independently archived official clock and bank occur just once, despite multiple source entries.
        released=[r for r in display if r['feature_sha256']==controls['official']['feature_sha256']]
        self.assertEqual(len(released),2)
        annotated=[r for r in display if r['t5_minus_fixed_ff_fid']]
        self.assertEqual([r['method'] for r in annotated],[reader.PANEL+'/adaptive'])

    def test_changed_reference_recomputes_t5_arms_and_deletes(self):
        from types import SimpleNamespace
        rng=np.random.default_rng(12)
        cohort=[dict(id=str(i),category=str(i%10)) for i in range(100)]
        ref=rng.normal(size=(100,5))
        mats={a:rng.normal(loc=i*.1,size=(100,5)) for i,a in enumerate(reader.DISPLAY)}
        labels=reader.final.terminal.groups(cohort)
        old=reader.final.estimates(mats,ref+.2,labels)
        common_scores=reader.final.estimates(mats,ref,labels)
        points=[dict(method=a,fid=common_scores['scores'][a]['fid'],score_sha256='signed',
                     feature_sha256=a,feature_path=a,parameters_json=json.dumps(dict(reference_array_sha256='previous')))
                for a in reader.DISPLAY]
        pairs=[dict(model='flux',protocol=reader.PANEL,candidate='adaptive',baseline=c,contrast='adaptive_minus_'+c,
                    source_sha256='signed',difference=old['paired']['adaptive_minus_'+c]['delta'],
                    approximate_t95=old['paired']['adaptive_minus_'+c]['approximate_t95']) for c in reader.final.prior.STATIC]
        result=reader.common_contrasts(plot,SimpleNamespace(values={}),points,pairs,cohort,ref,'new',lambda p,a,h,ids:(h,mats[a]))
        for d in result:
            self.assertEqual(d['reference'],'common_array_recomputed')
            expected=common_scores['paired'][d['contrast']]
            self.assertAlmostEqual(expected['delta'],d['difference'])
            np.testing.assert_allclose(expected['approximate_t95'],d['approximate_t95'])
