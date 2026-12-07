"""CPU checks for the five-way SANA score/latency presentation."""
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import plot_deployment_summary as charts
import plot_fid_latency as plotting
import plot_sana_joint400 as reader
import sana_joint400 as joint


class JointScopeTests(TestCase):
    def test_registration_uses_only_source_choices_and_covers_all_projections(self):
        with TemporaryDirectory() as tmp, patch.object(joint,'OUT',Path(tmp)):
            original=joint.read
            opened=[]
            def read(path):
                opened.append(path.name)
                if path.name in ('confirmation.json','latency.json','completion.json'):
                    self.fail('Registration read a held-out result')
                return original(path)
            with patch.object(joint,'read',side_effect=read):
                rows,_,selection,_=joint.prepare()
            self.assertEqual(len(rows),400)
            self.assertEqual(set(selection['roles']),set(joint.ROLES))
            self.assertEqual({a:v['native'] for a,v in selection['coverage'].items()},
                {a:(0 if a=='bf16' else 160 if a=='bf16_text_kv' else 200) for a in selection['arms']})
            self.assertEqual(len(selection['arms']),len(set(selection['physical'].values())))
            self.assertNotIn('confirmation.json',opened)

    def test_joint_timing_precedes_donor_scoring_and_speed_uses_its_medians(self):
        arms=list(joint.ROLES)
        times=dict(zip(arms,[1.5,1.,.9,.91,.92],strict=True))
        called=[]
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            out=Path(tmp)
            stack.enter_context(patch.object(joint,'OUT',out))
            for name in ('selection.json','execution.json','latency.json'):
                joint.record(out/name,{})
            scope_dir,local_dir=out/'scope',out/'local'
            for d in (scope_dir,local_dir):
                joint.record(d/'completion.json',{})
            stack.enter_context(patch.object(joint.scope,'OUT',scope_dir))
            stack.enter_context(patch.object(joint.objective,'OUT',local_dir))
            rows=[dict(id=str(i),category=str(i%10)) for i in range(400)]
            selection=dict(arms=arms,manifest_sha256='rows',coverage={})
            stack.enter_context(patch.object(joint,'prepare',return_value=(rows,{},selection,{})))
            def timing(*args):
                called.append('timing')
                return dict(median_seconds=times)
            def quality(*args):
                self.assertEqual(called,['timing'])
                called.append('quality')
                return dict(scores={},deleted_fids={},contrasts={}),{},{}
            stack.enter_context(patch.object(joint,'time_joint',side_effect=timing))
            stack.enter_context(patch.object(joint,'quality',side_effect=quality))
            joint.run('measure')
            self.assertEqual(called,['timing','quality'])
            report=joint.read(out/'confirmation.json')
            self.assertEqual(report['speedup_vs_bf16'],{a:1.5/v for a,v in times.items()})

    def test_pending_joint_timing_publishes_no_points(self):
        with TemporaryDirectory() as tmp, patch.object(joint,'OUT',Path(tmp)),patch.object(plotting,'rel',side_effect=str):
            points,ints,pending=[],[],[]
            reader.collect(plotting,points,ints,pending)
            self.assertEqual(points,[])
            self.assertEqual(ints,[])
            self.assertEqual(len(pending),1)

    def test_verified_five_arm_reader_and_main_csv_use_one_clock(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            base, local, scope, out=[root/name for name in ('original','local','scope','joint')]
            stack.enter_context(patch.object(joint,'OUT',out))
            stack.enter_context(patch.object(joint.scope,'PARENT',base))
            stack.enter_context(patch.object(joint.scope,'OUT',scope))
            stack.enter_context(patch.object(joint.objective,'OUT',local))
            stack.enter_context(patch.object(plotting,'ROOT',root))
            rows=[dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
            joint.record(base/'confirm400.json',rows)
            arms=list(joint.ROLES)
            physical={a:'hash-'+a for a in arms}
            coverage={a:dict(native=(0 if a=='bf16' else 160 if a=='bf16_text_kv' else 200),total=200) for a in arms}
            sel=dict(arms=arms,physical=physical,roles={a:a for a in arms},gains={},coverage=coverage,
                     ordered_rows_sha256=joint.parent.objhash(rows),manifest_sha256=joint.digest(base/'confirm400.json'))
            joint.record(out/'selection.json',sel)
            joint.record(out/'execution.json',dict(arms=arms,physical=physical))
            run=joint.digest(out/'execution.json')
            times={a:1.5-i*.1 for i,a in enumerate(arms)}
            clock=dict(run=run,order=joint.masked.timing_order(rows,arms),warmup=3,timed=10,median_seconds=times,
                       samples={a:[dict(id=r['id'],seed=r['seed'],seconds=times[a]) for r in rows[3:13]] for a in arms})
            joint.record(out/'latency.json',clock)
            sources,scores={},{}
            lr=dict(scores={},features={},physical={})
            sr=dict(scores={},sources={},roles={},physical={})
            for i,a in enumerate(arms):
                feature=root/(a+'.npz')
                feature.write_bytes(bytes([i]))  # Byte lineage only; extraction is verified by the study.
                proof=dict(feature=feature.name,sha256=joint.digest(feature),run='source-run')
                sources[a]=proof
                scores[a]=dict(fid=100.+i)
                if a in joint.scope.NEW:
                    sr['scores'][a],sr['sources'][a],sr['roles'][a],sr['physical'][a]=scores[a],proof,a,physical[a]
                else:
                    k=joint.DONORS[a]
                    lr['scores'][k],lr['features'][k],lr['physical'][k]=scores[a],proof,physical[a]
            for folder,v in [(local,lr),(scope,sr)]:
                joint.record(folder/'confirmation.json',v)
                joint.record(folder/'completion.json',dict(confirmation_sha256=joint.digest(folder/'confirmation.json')))
            result=dict(run=run,n=400,selection_sha256=joint.digest(out/'selection.json'),latency_sha256=joint.digest(out/'latency.json'),
                        manifest_sha256=sel['manifest_sha256'],coverage=coverage,median_seconds=times,sources=sources,scores=scores,
                        group_assignments_sha256='groups',contrasts={},speedup_vs_bf16={a:times['bf16']/times[a] for a in arms},
                        donor_receipts={x.name:joint.digest(x/'completion.json') for x in (scope,local)})
            joint.record(out/'confirmation.json',result)
            joint.record(out/'completion.json',dict(status='measured',n=400,run=run,latency_sha256=result['latency_sha256'],
                         selection_sha256=result['selection_sha256'],confirmation_sha256=joint.digest(out/'confirmation.json')))
            points,intervals,pending=[],[],[]
            reader.collect(plotting,points,intervals,pending)
            self.assertEqual([r['method'] for r in points],arms)
            self.assertEqual({r['timing_source'] for r in points},{'joint/latency.json'})
            self.assertEqual({r['calls'] for r in points},{10})
            charts.draw(points,out,plotting.STYLE)
            with (out/'fid_latency_main.csv').open() as stream:
                csv_rows=list(csv.DictReader(stream))
            self.assertEqual(len(csv_rows),5)
            self.assertEqual(csv_rows[-1]['native_projection_count'],'200')
            self.assertAlmostEqual(float(csv_rows[-1]['speedup_vs_bf16']),times['bf16']/times[arms[-1]])
            (root/'bf16.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'feature'):
                reader.collect(plotting,[],[],[])

    def test_joint_panel_precedes_legacy_2000_but_yields_to_final5000(self):
        def row(protocol):
            return dict(model='sana',protocol=protocol,count=400,quality_manifest_sha256='q',ids_sha256='ids',steps=20,
                        resolution=1024,seconds=1.,fid=100.,calls=10,method='svd')
        data=[row('sana_radius2000'),row(reader.PANEL)]
        self.assertEqual(charts.panel_rows(data,'sana'),[data[1]])
        data.append(row('sana_masked_kv5000'))
        self.assertEqual(charts.panel_rows(data,'sana'),[data[-1]])


if __name__=='__main__':
    main()
