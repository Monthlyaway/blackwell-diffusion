"""CPU verification of the common MJHQ5000 chart using synthetic temporary evidence."""
import csv
from contextlib import ExitStack
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_common_native_final as common
import plot_fid_latency as plot
from search_fid_features import fid_terms


class CommonNative(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.results = self.root/'results'
        self.output = self.root/'figures'
        self.output.mkdir()
        self.stack.enter_context(patch.object(plot,'ROOT',self.root))
        self.stack.enter_context(patch.object(plot,'RESULTS',self.results))
        self.ids = [f'fixture-{i}' for i in range(5000)]
        jpg = self.file('images/reference.jpg',b'one fixture used in all rows')
        self.image_sha = plot.digest(jpg)
        self.manifest = self.js('results/fid_protocol/final5000.json',
                                [dict(id=k,reference_image=str(jpg),seed=i) for i,k in enumerate(self.ids)])
        self.protocol = self.js('results/fid_protocol/unified_native_final5000/protocol.json',
                                dict(files=dict(final_manifest=self.proof(self.manifest))))
        self.arrays = {}
        self.native_refs = {}
        self.raw = np.arange(3,dtype=np.float32)[:,None]
        self.fid = SimpleNamespace(fid=lambda a,b:fid_terms(a[1],b[1])['fid'])
        self.bank_reader = common.bank
        self.stack.enter_context(patch.object(common,'bank',side_effect=self.tiny_verified_bank))
        self.authentic = {}
        self.paired = []
        import unified_sana_flux_final5000 as sf
        import flux_dev_unified_final5000 as dev
        self.stack.enter_context(patch.object(sf,'verify',side_effect=self.verified))
        self.stack.enter_context(patch.object(dev,'verify',side_effect=lambda:self.verified('flux_dev')))

    def verified(self,model):
        marker = self.marker(model)
        if self.authentic[model] != plot.read(marker):
            raise ValueError('Swapped native model or role source')
        return self.authentic[model]

    def file(self,relative,payload):
        path = self.root/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)
        return path

    def js(self,rel,obj):
        return self.file(rel,json.dumps(obj).encode())

    def proof(self,path):
        return dict(path=plot.rel(path),sha256=plot.digest(path))

    def marker(self,model):
        return self.results/model/'unified_native_final5000_v1/completion.json'

    def features(self,which,x):
        path = self.file(which,which.encode())
        self.arrays[path] = x
        return path

    def tiny_verified_bank(self,p,name,sha,ids,*,images=None):
        path = p.ROOT/name
        self.assertEqual(p.digest(path),sha)
        if ids != self.ids:
            raise ValueError('Invalid ordered population')
        if images is not None:
            self.assertEqual(images,[self.image_sha]*5000)
        return sha,self.arrays[path]

    def normalized(self,model,status):
        folder = self.marker(model).parent
        folder.mkdir(parents=True,exist_ok=True)
        self.native_refs[model] = self.features(plot.rel(folder/'real.npz'),self.raw+.125)
        ref = self.native_refs[model]
        roles = {}
        for i, role in enumerate(sorted(common.REQUIRED[model]),1):
            q = self.role(folder,role,i,ref)
            roles[role] = q
        result = dict(model=model,status=status,n=5000,steps=common.STEPS[model],resolution=1024,roles=roles,
                      new_images=0 if status=='inherited' else 5000*len(roles),generated_roles=[] if status=='inherited' else list(roles),
                      common_manifest_sha256=plot.digest(self.manifest),ordered_ids_sha256=common.row_hash(self.ids),
                      reference_feature_path=plot.rel(ref),reference_archive_sha256=plot.digest(ref),
                      reference_array_sha256=common.matrix_sha(self.arrays[ref]),reference_images_sha256=common.row_hash([self.image_sha]*5000))
        self.js(plot.rel(self.marker(model)),result)
        self.authentic[model] = copy.deepcopy(result)
        return result

    def role(self,folder,name,shift,ref):
        d = folder/name
        p = self.features(plot.rel(d/'features.npz'),self.raw+shift)
        cfg = self.js(plot.rel(d/'config.json'),dict(name=name,gains=[1.,1.]))
        val = self.fid.fid((None,self.arrays[p]),(None,self.arrays[ref]))
        score = self.js(plot.rel(d/'fid.json'),dict(fid=val,features_sha256=plot.digest(p),config_sha256=plot.digest(cfg)))
        samples = [dict(id=k,seed=i,seconds=i+1.) for i,k in enumerate(self.ids[:10])]
        secs = 5.5
        clock = self.js(plot.rel(d/'timing.json'),dict(samples=samples,median_seconds=secs,warmup=3))
        return dict(label=name,gains=[1.,1.],fid=val,feature_path=plot.rel(p),feature_sha256=plot.digest(p),
                    feature_array_sha256=common.matrix_sha(self.arrays[p]),config=self.proof(cfg),source=self.proof(score),
                    physical={'fixture':name},median_seconds=secs,samples=samples,warmup=3,repeats=10,
                    timing_source=plot.rel(clock),timing_sha256=plot.digest(clock),timing_arm=name)

    def row(self,model,name,role,protocol):
        path = self.root/role['feature_path']
        arm = plot.Arm(path,role['feature_sha256'],role['fid'],dict(samples=role['samples'],median_seconds=role['median_seconds']),
                       role['physical'],[name],name,role['label'],'svd')
        return plot.development_row(model,protocol,arm,5000,self.ids,plot.digest(self.manifest),
                                    common.STEPS.get(model,20),self.root/role['source']['path'],self.root/role['timing_source'],self.protocol)

    def pixart(self,rows,reference=None):
        dst = self.results/'pixart/masked_kv_final5000_v1'
        p = self.features(plot.rel(dst/'ordinary/features/reference.npz'),self.raw if reference is None else reference)
        role_map = {'svd32':'svd32','fid':'half_keys_values'}
        hashes = {'reference':plot.digest(p)}
        measured = {}
        for i,(key,name) in enumerate(role_map.items(),1):
            arm = self.role(dst,name,i,p)
            hashes[name] = arm['feature_sha256']
            measured[name] = self.row('pixart',name,arm,'pixart_masked_kv5000')
        score = self.js(plot.rel(dst/'confirmation.json'),dict(roles=role_map,feature_sha256=hashes))
        clock = self.js(plot.rel(dst/'latency.json'),dict(session='ordinary-kv'))
        for r in measured.values():
            r.update(score_sha256=plot.digest(score),score_source=plot.rel(score),
                     timing_sha256=plot.digest(clock),timing_source=plot.rel(clock))
            rows.append(r)
        delta=measured['half_keys_values']['fid']-measured['svd32']['fid']
        self.paired=[dict(model='pixart',protocol='pixart_masked_kv5000',primary=True,contrast='fid_minus_svd32',
                          candidate='half_keys_values',baseline='svd32',difference=delta,approximate_t95=[delta-.3,delta+.3],
                          source_sha256=plot.digest(score),timing_sha256=plot.digest(clock),
                          candidate_feature_sha256=hashes['half_keys_values'],control_feature_sha256=hashes['svd32'])]
        self.js(plot.rel(dst/'completion.json'),dict(status='measured',n=5000,confirmation_sha256=plot.digest(score)))
        return p

    def publish(self,rows,markers,paired=()):
        return common.publish(plot,self.fid,rows,markers,self.output,plot.STYLE,[],paired=[*self.paired,*paired])

    def test_verified_bf16_anchor_is_scored_once_and_keeps_its_clock(self):
        rows = []
        root = self.results/'flux_dev/common_bf16_final5000_v1'
        path = self.pixart(rows)
        real = (plot.digest(path),self.arrays[path])
        proof = self.js(plot.rel(root/'protocol.json'),{"method":"full BF16"})
        arm = self.role(root,'bf16',2,path)
        clock = arm['timing_source']
        end = dict(model='flux_dev',method='bf16',status='measured',steps=50,resolution=1024,n=5000,
                   panel_sha256=plot.digest(self.manifest),protocol_sha256=plot.digest(proof),fid=arm['fid'],
                   real_matrix_dtype='float32',real_matrix_sha256=common.matrix_sha(real[1]),
                   feature_path=arm['feature_path'],features_sha256=arm['feature_sha256'],
                   timing_source=clock,timing_sha256=arm['timing_sha256'],timing_session='BF16 dedicated',
                   seconds=[s['seconds'] for s in arm['samples']])
        marker = self.js(plot.rel(root/'completion.json'),end)
        def collect():
            return common.bf16_anchors(plot,plot.read(self.manifest),plot.digest(self.manifest),real,
                                       common.matrix_sha(real[1]),self.fid,rows)
        self.assertEqual(collect(),{})
        def seal():
            self.file(plot.rel(root/'verified.sha256'),f'{plot.digest(marker)}  {plot.rel(marker)}\n'.encode())
        seal()
        self.assertEqual(collect()['flux_dev']['common_reference_fid'],arm['fid'])
        collect()
        self.assertEqual([(r['label'],r['timing_source']) for r in rows if r['model']=='flux_dev'],[('BF16',clock)])
        self.js(plot.rel(marker),dict(end,steps=4))
        with self.assertRaisesRegex(ValueError,'Changed verified BF16'):
            collect()
        seal()
        with self.assertRaisesRegex(ValueError,'Different full BF16'):
            collect()
        self.js(plot.rel(marker),dict(end,fid=end['fid']+1))
        seal()
        with self.assertRaisesRegex(ValueError,'BF16 FID disagrees'):
            collect()

    def test_real_bank_validates_order_pixels_and_extractor(self):
        x = np.zeros((3,2048),dtype=np.float32)
        path = self.root/'bank.npz'
        meta = dict(mode='clean',tf32=False,device='cuda',batch_size=8,image_hashes=['a','b','c'])
        ids = ['1','2','3']
        np.savez(path,features=x,ids=ids,provenance=json.dumps(meta))
        sha = plot.digest(path)
        self.assertEqual(self.bank_reader(plot,path,sha,ids,images=meta['image_hashes'])[1].shape,x.shape)
        with self.assertRaises(ValueError):
            self.bank_reader(plot,path,sha,ids[::-1],images=meta['image_hashes'])
        with self.assertRaises(ValueError):
            self.bank_reader(plot,path,sha,ids,images=meta['image_hashes'][::-1])
        np.savez(path,features=x,ids=ids,provenance=json.dumps(dict(meta,tf32=True)))
        with self.assertRaises(ValueError):
            self.bank_reader(plot,path,plot.digest(path),ids,images=meta['image_hashes'])

    def test_partial_does_not_publish(self):
        rows = []
        self.assertFalse(self.publish(rows,common.collect(plot,self.fid,rows)))
        self.normalized('flux_dev','measured')
        markers = common.collect(plot,self.fid,rows)
        self.assertFalse(self.publish(rows,markers))
        self.assertFalse((self.output/'common_final5000').exists())
        self.assertEqual({r['model'] for r in rows},{'flux_dev'})

    def test_all_native_sources_without_pixart_do_not_publish(self):
        rows=[]
        for model in common.STEPS:
            self.normalized(model,'measured')
        markers=common.collect(plot,self.fid,rows)
        self.assertEqual(set(markers),set(common.STEPS))
        self.assertFalse(self.publish(rows,markers))
        self.assertFalse((self.output/'common_final5000').exists())

    def test_missing_inherited_point_rejected_before_rendering(self):
        rows=[]
        for model in common.STEPS:
            self.normalized(model,'inherited' if model=='sana' else 'measured')
        markers=common.collect(plot,self.fid,rows)
        self.pixart(rows)
        with self.assertRaises(ValueError):
            self.publish(rows,markers)
        self.assertFalse((self.output/'common_final5000').exists())

    def test_partial_fresh_keeps_inherited_bank_and_all_study_plot_registration(self):
        result = self.normalized('flux','measured')
        new = result['roles']['custom_unit']
        old = result['roles']['official']
        result.update(generated_roles=['custom_unit'],new_images=5000)
        self.js(plot.rel(self.marker('flux')),result)
        self.authentic['flux'] = copy.deepcopy(result)
        rows=[]
        common.collect(plot,self.fid,rows)
        by_method = {r['method']:r for r in rows}
        for name,role in [('official',old),('custom_unit',new)]:
            self.assertEqual(by_method[name]['feature_path'],role['feature_path'])
            self.assertEqual(by_method[name]['score_source'],role['source']['path'])
        plot.render(rows,[],self.output)
        self.assertTrue((self.output/'fid_latency.pdf').read_bytes().startswith(b'%PDF-'))
        self.assertTrue((self.output/'fid_latency.png').read_bytes().startswith(b'\x89PNG'))

    def test_wrong_manifest_and_missing_role(self):
        orig = self.normalized('flux','measured')
        for k,v in [('ordered_ids_sha256',common.row_hash(self.ids[::-1])),('roles',{'official':orig['roles']['official']})]:
            with self.subTest(k=k):
                self.js(plot.rel(self.marker('flux')),dict(orig,**{k:v}))
                with self.assertRaises(ValueError):
                    common.collect(plot,self.fid,[])

    def test_conflicting_role_sources_rejected(self):
        orig = self.normalized('sana','measured')
        orig['roles']['i3'],orig['roles']['svd'] = orig['roles']['svd'],orig['roles']['i3']
        self.js(plot.rel(self.marker('sana')),orig)
        with self.assertRaises(ValueError):
            common.collect(plot,self.fid,[])

    def test_promoted_methods_arrive_independently_and_keep_their_own_controls(self):
        rows=[]
        controls={m:self.normalized(m,'measured') for m in common.STEPS}
        markers=common.collect(plot,self.fid,rows)
        canonical=self.pixart(rows)
        roles={'sana':{'selected':'k4_v0','baseline':'k0_v0'},
               'pixart':{'full':'full_0','svd32':'svd32','grid_center':'grid_center','svd32_kv_bf16':'mixed'}}
        for model,r in roles.items():
            folder=common.PROMOTED[model][0]
            gains={'gains':[1.,0.]} if model=='sana' else {'gain':[.75,.503]}
            self.js(f'results/{model}/{folder}/selection.json',dict(advance=True,roles=r,**gains))
            self.file(f'results/{model}/{folder}/confirmation.json',b'incomplete')
        target=self.output/'common_final5000'
        self.assertTrue(self.publish(rows,markers))
        status=plot.read(target/'sources.json')['promoted_selections']
        self.assertEqual({m:d['status'] for m,d in status.items()},{'sana':'pending','pixart':'pending'})

        for model in ('sana','pixart'):
            folder,protocol,*_=common.PROMOTED[model]
            root=self.results/model/folder
            select=root/'selection.json'
            hashes={}
            medians={}
            additions=[]
            clock=self.js(plot.rel(root/'latency.json'),dict(session=protocol))
            for role,name in roles[model].items():
                measured=controls['sana']['roles']['svd'] if (model,role)==('sana','baseline') else self.role(root,name,1+len(additions),canonical)
                r=self.row(model,name,measured,protocol)
                r.update(timing_source=plot.rel(clock),timing_sha256=plot.digest(clock),selection_source=plot.rel(select),
                         selection_sha256=plot.digest(select),seconds=3.5,min_seconds=3.1,max_seconds=3.9)
                additions.append(r)
                hashes[name]=r['feature_sha256']
                medians[name]=r['seconds']
            report=self.js(plot.rel(root/'confirmation.json'),dict(feature_sha256=hashes,median_seconds=medians))
            self.js(plot.rel(root/'completion.json'),dict(status='measured',n=5000,selection_sha256=plot.digest(select),
                                                     confirmation_sha256=plot.digest(report),latency_sha256=plot.digest(clock)))
            for r in additions:
                r.update(score_source=plot.rel(report),score_sha256=plot.digest(report))
            rows.extend(additions)
            with self.assertRaisesRegex(ValueError,'Missing promoted winner'):
                self.publish(rows[:-1],markers)
            with self.assertRaisesRegex(ValueError,'another quality source or timing session'):
                self.publish([*rows[:-1],dict(rows[-1],timing_source='unrelated/latency.json')],markers)
            self.assertTrue(self.publish(rows,markers))
            status=plot.read(target/'sources.json')['promoted_selections']
            self.assertEqual(status[model]['timing_sha256'],plot.digest(clock))
            self.assertEqual(status[model]['status'],'measured')
            if model=='sana':
                self.assertEqual(status['pixart']['status'],'pending')
            with (target/'fid_latency_main.csv').open() as f:
                chart=list(csv.DictReader(f))
            matched=[r for r in chart if r['source_protocol']==protocol and r['model']==model]
            self.assertEqual({r['method'].split('/',1)[1] for r in matched},set(roles[model].values()))
            self.assertEqual({(r['timing_source'],r['timing_sha256']) for r in matched},{(plot.rel(clock),plot.digest(clock))})
            self.assertEqual(len({r['common_timing_session'] for r in matched}),1)
            if model=='sana':
                self.assertIn('FID-selected text K',{r['label'] for r in matched})
                copies=[r for r in chart if r['feature_sha256']==hashes['k0_v0']]
                self.assertEqual(len(copies),2)
                self.assertEqual(len({r['common_timing_session'] for r in copies}),2)

    def test_inherited_fresh_and_all_comparable_scores_and_files(self):
        rows = []
        for m,status in [('sana','inherited'),('flux','measured'),('flux_dev','measured')]:
            result = self.normalized(m,status)
            if status == 'inherited':
                rows.extend(self.row(m,k,v,'fresh_final5000') for k,v in result['roles'].items())
        markers = common.collect(plot,self.fid,rows)
        canonical = self.pixart(rows)
        extra = self.role(self.results/'pixart/other_final','extra_coordinate',6,canonical)
        rows.append(self.row('pixart','extra_coordinate',extra,'pixart_line5000'))
        self.assertTrue(self.publish(rows,markers))
        out = self.output/'common_final5000'
        self.assertEqual((out/'fid_latency_main.png').read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
        self.assertTrue((out/'fid_latency_main.pdf').read_bytes().startswith(b'%PDF-'))
        with (out/'fid_latency_main.csv').open() as f:
            chart = list(csv.DictReader(f))
        report = plot.read(out/'sources.json')
        winner, = [r for r in chart if r.get('kv_minus_svd32_fid')]
        self.assertEqual(winner['method'],'pixart_masked_kv5000/half_keys_values')
        self.assertEqual(report['pixart_kv5000_primary'],self.paired[0])
        self.assertEqual([float(winner[k]) for k in ('kv_minus_svd32_t95_lo','kv_minus_svd32_t95_hi')],
                         self.paired[0]['approximate_t95'])
        expected = {r['feature_sha256'] for r in rows}
        self.assertEqual({entry['feature_sha256'] for entry in report['points'].values()},expected)
        self.assertEqual({(r['model'],r['label'],r['score_source']) for r in chart},
                         {(r['model'],r['label'],r['score_source']) for r in rows})
        for row in rows:
            source = next(s for s in report['points'].values() if s['feature_sha256']==row['feature_sha256'])
            self.assertAlmostEqual(source['common_reference_fid'],
                self.fid.fid((None,self.arrays[self.root/row['feature_path']]),(None,self.arrays[canonical])))
            self.assertEqual(source['score_source'],row['score_source'])
            self.assertEqual(source['score_sha256'],row['score_sha256'])
        self.assertEqual(set(r['model'] for r in chart),{'pixart','sana','flux','flux_dev'})


if __name__=='__main__':
    unittest.main()
