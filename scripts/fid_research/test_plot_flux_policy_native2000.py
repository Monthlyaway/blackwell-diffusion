from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_policy_native_quality as study
import plot_deployment_summary as summary
import plot_fid_latency as plot
import plot_flux_policy_native2000 as reader


class NativePolicyPanel(unittest.TestCase):
    def setUp(self):
        self.s = ExitStack()
        self.addCleanup(self.s.close)
        tmp = Path(self.s.enter_context(TemporaryDirectory()))
        results = tmp/'results'
        parent = results/'flux/policy_expected_fid_exploratory_v1'
        self.root = parent/'ordinary_quality2000'
        self.clock = parent/'native_clock'
        self.control = results/'flux/context_gain_confirm2000_v1'
        self.manifest = results/'fid_protocol/verification2000.json'
        self.shared = results/'flux/prospective_supervisors_v1'
        for obj,values in [(plot,dict(ROOT=tmp,RESULTS=results)),
                           (study,dict(OUT=self.root,EXECUTION=self.root/'execution.json',FEATURES=self.root/'features.npz')),
                           (study.timer,dict(OUT=self.clock,RESULT=parent/'confirm2000.json')),
                           (study.controls,dict(OUT=self.control,PANEL=self.manifest,NATIVE=self.control/'native_execution.json',
                                                FEATURES=self.control/'features.npz')),
                           (study.controls.donor,dict(SHARED=self.shared))]:
            self.s.enter_context(patch.multiple(obj,**values))
        self.gate = self.s.enter_context(patch.object(study,'qualified'))
        self.reg = self.s.enter_context(patch.object(study.timer,'register',return_value=({'plan':1},None,[0],None,None)))
        self.check = self.s.enter_context(patch.object(study.timer,'check_session'))
        self.metrics = self.s.enter_context(patch.object(plot,'FeatureMetrics',autospec=True)).return_value
        self.points, self.pairs = [], []

    def put(self, path, content):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(content,sort_keys=True))
        return plot.digest(path)

    def collect(self):
        reader.collect(plot,self.metrics,self.points,self.pairs)

    def test_absent_then_partial_has_no_side_effects(self):
        self.points.append({'prior':'unchanged'})
        self.collect()
        self.put(self.root/'gate.json',{'eligible':True})
        self.put(self.root/'generation.json',{'partial':True})
        self.collect()
        self.assertEqual((self.points,self.pairs),([{'prior':'unchanged'}],[]))
        self.gate.assert_not_called()
        self.metrics.fid.assert_not_called()

    def test_closed_has_no_point(self):
        self.gate.return_value = False
        protocol = self.put(self.root/'protocol.json',{})
        clock = self.put(self.clock/'completion.json',{'status':'not_advanced'})
        self.put(self.root/'gate.json',{'eligible':False})
        self.put(self.root/'completion.json',dict(protocol=protocol,clock=clock,status='not_advanced',fresh_native_images=0))
        self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))
        self.reg.assert_not_called()

    def measured(self):
        self.gate.return_value = True
        protocol = self.put(self.root/'protocol.json',{})
        self.put(self.root/'gate.json',{'eligible':True})
        live_run = self.put(study.EXECUTION,{'arm':'ordinary_expected_fid'})
        old_run = self.put(study.controls.NATIVE,{'arm':'adaptive'})
        parent = self.root.parent
        selection = parent/'selection.json'
        self.put(parent/'confirm2000_protocol.json',dict(development={plot.rel(selection):self.put(selection,{'policy':'rb'})}))
        rows = [dict(id=str(i)) for i in range(2000)]
        panel = self.put(self.manifest,rows)
        names = ('reference',*reader.DISPLAY)
        # Constant Inception vectors, active only on dimension 0. Both covariance terms vanish.
        vectors = np.zeros((len(names),2048),np.float32)
        vectors[:,0] = np.arange(len(names))
        data = {a:(a,np.broadcast_to(vectors[i],(len(rows),2048))) for i,a in enumerate(names)}
        src = {a:dict(path=plot.rel(parent/(a+'.npz')),sha256=a) for a in ('reference','unit','challenger','official')}
        policy = dict(mode='clean')
        ids = [r['id'] for r in rows]
        high = np.arange(len(rows))<301
        generation = self.put(self.root/'generation.json',{'n':2000})
        self.put(self.shared/'design.json',dict(feature_policy=policy))
        self.put(self.control/'routes.json',{})
        offline = self.put(study.timer.RESULT,{'kind':'offline'})
        for name,run,path in [('live',live_run,study.FEATURES),('old_t5',old_run,study.controls.FEATURES)]:
            hashes = [name+i for i in ids]
            metadata = dict(**policy,config_sha256=run,image_hashes=hashes)
            np.savez_compressed(path,ids=ids,features=data[name][1],provenance=json.dumps(metadata))
            if name=='live':
                extraction = self.put(self.root/'extraction.json',dict(generation=generation,policy=policy,sha256=plot.digest(path)))
                self.s.enter_context(patch.object(study,'generation',return_value=(rows,[],hashes,high)))
            else:
                old_extract = self.put(self.control/'extraction.json',{'feature_sha256':plot.digest(path)})
                old = self.put(self.control/'outcome.json',dict(native_run=run,extraction=old_extract,sources={
                    'adaptive':dict(path=plot.rel(path),sha256=plot.digest(path)), 'reference':src['reference']}))
                self.s.enter_context(patch.object(study.controls,'ordinary',return_value=([],hashes)))
        self.s.enter_context(patch.object(study.controls.replay,'physical_banks',side_effect=lambda r:({k:data[k][1] for k in src},src.copy())))
        self.s.enter_context(patch.object(study.controls,'source_control_checks'))
        self.metrics.fid.side_effect = lambda a,b:float((a[1][0,0]-b[1][0,0])**2)
        def contrast(a,b,real,groups,seed):
            delta = self.metrics.fid(a,real)-self.metrics.fid(b,real)
            return dict(difference=delta,approximate_t95=[delta,delta],groups=groups,seed=seed)
        self.metrics.contrast.side_effect = contrast
        scores = {a:self.metrics.fid(data[a],data['reference']) for a in reader.DISPLAY}
        pairs = {}
        for a in reader.DISPLAY:
            if a!='live':
                delta = scores['live']-scores[a]
                pairs[a] = dict(delta=delta,t95=[delta,delta])
        stats = dict(scores=scores,paired_live_minus=pairs,groups=np.random.default_rng(20261207).permutation(2000).reshape(10,-1).tolist())
        medians = dict(unit=1.,challenger=2.,t5=3.,rb=4.)
        raw = dict(median_seconds=medians,samples={a:[dict(seconds=d)]*10 for a,d in medians.items()})
        self.raw_path = self.clock/'sessions/own/latency.json'
        receipt = dict(status='measured',session='own',files={'latency':self.put(self.raw_path,raw)})
        self.check.return_value = medians
        clock = self.clock/'completion.json'
        clock_hash = self.put(clock,receipt)
        (self.clock/'verified.sha256').write_text(clock_hash+'  '+plot.rel(clock)+'\n')
        official = self.shared/'latency.json'
        official_time = self.put(official,dict(measurements={'official':{'baseline':dict(samples=[dict(seconds=5.)]*10,median_seconds=5.)}}))
        self.points.append(dict(model='flux',protocol='flux_context2000',method='official',feature_sha256=src['official']['sha256'],
                                timing_source=plot.rel(official),timing_sha256=official_time,quality_manifest_sha256=panel))
        self.put(self.control/'verified.sha256',{})
        result = dict(protocol=protocol,clock=clock_hash,status='measured',reference_n=2000,fresh_native_images=2000,median_seconds=medians,
                      statistics=stats,high_count=301,prior_t5=old,sources=src,offline=offline,
                      generation=generation,extraction=extraction)
        self.put(self.root/'completion.json',result)
        return result

    def test_four_arms_use_own_clock_and_release_uses_its_separate_clock(self):
        self.measured()
        self.collect()
        self.check.assert_called_once()
        panel = summary.panel_rows(self.points,'flux')
        self.assertEqual({r['method']:r['seconds'] for r in panel},dict(unit=1.,challenger=2.,old_t5=3.,live=4.,official=5.))
        self.assertEqual({r['method']:r['common_timing_session'] for r in panel},
                         dict(unit='T1',challenger='T1',old_t5='T1',live='T1',official='T2'))
        self.assertTrue(all(r['calls']==10 and r['count']==2000 and r['protocol']==reader.PANEL for r in panel))
        self.assertEqual({r['baseline'] for r in self.pairs},set(reader.DISPLAY)-{'live'})
        self.assertEqual([r['baseline'] for r in self.pairs if r['primary']],['old_t5'])
        with self.assertRaisesRegex(ValueError,'Missing ordinary'):
            summary.panel_rows([r for r in self.points if r['method']!='old_t5'],'flux')

    def test_foreign_clock_and_updated_sample_file_fail_without_partial_publication(self):
        result = self.measured()
        self.put(self.root/'completion.json',{**result,'clock':'foreign'})
        with self.assertRaisesRegex(ValueError,'different sessions'):
            self.collect()
        self.put(self.root/'completion.json',result)
        self.put(self.raw_path,{'raw':'changed'})
        with self.assertRaisesRegex(ValueError,'Raw RB session'):
            self.collect()
        self.assertEqual((len(self.points),self.pairs),(1,[]))

    def test_old_official_clock_and_live_score_are_bound_before_publication(self):
        result = self.measured()
        prior = self.points.pop()
        with self.assertRaisesRegex(ValueError,'Official reference'):
            self.collect()
        self.points.append(prior)
        result['statistics']['scores']['live'] += 1.
        self.put(self.root/'completion.json',result)
        with self.assertRaisesRegex(ValueError,'ordinary live feature matrix'):
            self.collect()
        self.assertEqual((self.points,self.pairs),([prior],[]))

    def test_live_features_must_match_generated_pngs(self):
        checksum = self.put(study.timer.RESULT,{'endpoint':'replay'})
        self.put(study.EXECUTION,{'native':'rb'})
        policy = {'mode':'clean'}
        self.put(self.shared/'design.json',dict(feature_policy=policy))
        self.put(self.root/'extraction.json',dict(generation='physical',policy=policy,sha256='feature'))
        with patch.object(study,'generation',return_value=([{'id':'row'}],[],['ordinary PNG'],np.array([True]))) as generate, patch.object(
                study.controls.donor,'read_feature',return_value=(np.array([[0]]),{'image_hashes':['donor PNG']})):
            with self.assertRaisesRegex(ValueError,'ordinary policy PNGs'):
                reader.banks(plot,study,dict(generation='physical',offline=checksum,high_count=1))
            generate.assert_called_once_with(True)


if __name__=='__main__':
    unittest.main()
