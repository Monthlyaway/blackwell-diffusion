"""Exercise SANA FID2000 plot ingestion with synthetic feature banks and both timing sources."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import plot_fid_latency as plot


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ZeroRealMetrics:
    """Exact empirical FID for one varying feature coordinate and all-zero reference."""
    def fid(self, generated, reference):
        assert not reference[1].any()
        x = generated[1][:,0].astype(np.float64)
        return float(x.mean()**2 + x.var(ddof=1))


def bank(path, ids, columns, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    features = np.zeros((len(ids), 2048), dtype=np.float32)
    features[:,0] = columns
    np.savez_compressed(path, ids=ids, features=features, provenance=json.dumps(fields))
    return plot.digest(path)


def write_fixture(base):
    results = base/'results'
    stable = results/'sana/stable_search400'
    study = results/'sana/radius_supervisor_verification2000_v1'
    source = results/'sana/radius_supervisor_v1/selection.json'
    data = results/'fid_protocol'
    rows = [dict(id=str(i),seed=i) for i in range(2000)]
    timed = [dict(id='t'+str(i),seed=2000+i) for i in range(400)]
    ids = [r['id'] for r in rows]
    save(data/'verification2000.json', rows)
    save(data/'search400.json', timed)
    panel_hash = plot.digest(data/'verification2000.json')
    save(data/'protocol.json', dict(panels={'verification2000':dict(n=2000,sha256=panel_hash)}))
    winners = dict(query_FID=[.9375,1.],anchored_KID_U=[1.0625,1.],radius_corrected_FID=[.9375,1.])
    roles = dict(svd=plot.gain_tag(plot.BASE,6),i3='i3_output_mse',**{k:plot.gain_tag(p,6) for k,p in winners.items()})
    units = {roles['svd']:dict(source='svd',gains=plot.BASE),roles['i3']:dict(source='i3',gains=plot.BASE)}
    units.update({roles[k]:dict(source='svd',gains=v) for k,v in winners.items()})
    save(source, dict(winners=winners))
    save(stable/'design.json',{})
    save(stable/'selection.json',{'selected':True})
    save(study/'embeddings.json',{'count':2400})
    assets = {kind:dict(config_sha256='cfg'+kind,state_fingerprint='weight'+kind) for kind in ('svd','i3')}
    policy = {'mode':'clean','device':'cuda','tf32':False}
    image_hashes = [f'h{i}' for i in range(2000)]
    design = dict(steps=20,resolution=1024,batch_size=1,roles=roles,configurations=units,source_configurations=assets,
                  parent_design_sha256=plot.digest(stable/'design.json'),selection_sha256=plot.digest(source),
                  feature_policy=policy,timing_manifest_sha256=plot.digest(data/'search400.json'),verification_rows_sha256=checksum(rows),
                  reference_ordered_sha256=checksum(image_hashes),verification_sha256=panel_hash)
    save(study/'protocol.json',design)
    ph = plot.digest(study/'protocol.json')
    refpath = stable/'svd/reference/verification2000/real.npz'
    refsha = bank(refpath,ids,0,dict(source='real MJHQ',image_hashes=image_hashes,**policy))
    groups = np.empty(2000,dtype=int)
    groups[np.random.default_rng(20261207).permutation(len(groups))] = np.repeat(np.arange(10),200)
    stable_boundary = plot.digest(stable/'selection.json')
    route = dict(protocol_sha256=ph,embeddings_sha256=plot.digest(study/'embeddings.json'),
                 stable_selection_sha256=stable_boundary,real_sha256=refsha,arms={})
    result = dict(complete=True,protocol_sha256=ph,groups=10,count=2000,seed=20261207,roles=roles,
                  stable_selection_sha256=stable_boundary,embedding_receipt_sha256=route['embeddings_sha256'],
                  reference_sha256=refsha,reference=str(refpath.relative_to(base)),scores={},contrasts={},evidence={},deployed_latency={})
    deleted = {}
    imports = {}
    for idx,(key, cfg) in enumerate(units.items()):
        name, gains = cfg['source'],cfg['gains']
        use_peer = name=='i3' or key==roles['svd']
        folder = (stable if use_peer else study)/name
        tag = plot.gain_tag(gains,6)
        dest = folder/'verification2000/native'/tag
        path = dest/'features.npz'
        save(folder/'source.json',assets[name])
        source_hash = plot.digest(folder/'source.json')
        values = (np.arange(2000)/2000 + idx).astype(np.float32)
        feature_hash = bank(path,ids,values,dict(gains=gains,source=source_hash,image_hashes=image_hashes,**policy))
        def analytic_fid(x):
            x = x.astype(np.float64)
            return float(x.mean()**2 + x.var(ddof=1))
        score = analytic_fid(values)
        deleted[key] = np.array([analytic_fid(values[groups!=i]) for i in range(10)])
        result['scores'][key] = dict(fid=score)
        save(dest/'fid.json',dict(count=2000,gains=gains,fid=score,features_sha256=feature_hash))
        save(dest/'gains.json',gains)
        save(dest/'manifest.json',rows)
        save(dest/'deployment.json',dict(gains=gains,count=2000,source=name,down_backend='native',
             design_sha256=design['parent_design_sha256'] if use_peer else ph,selection_sha256=stable_boundary if use_peer else design['selection_sha256']))
        moments = study/'moments'/(key+'.json')
        save(moments,dict(protocol_sha256=ph,features_sha256=feature_hash,reference_sha256=refsha,groups_sha256=checksum(groups.tolist()),
                          delete_group_fid=deleted[key].tolist()))
        ev = dict(source=name,gains=gains,reuse='stable' if use_peer else 'local',features=str(path.relative_to(base)),
                  features_sha256=feature_hash,source_sha256=source_hash,deployment_sha256=plot.digest(dest/'deployment.json'),moments_sha256=plot.digest(moments))
        result['evidence'][key] = ev
        route['arms'][key] = dict(stable_full=use_peer,stable_timing=use_peer,stable_score_sha256=plot.digest(dest/'fid.json') if use_peer else None)
        time_file = stable/'latency.json' if use_peer else study/'timings'/(name+'.json')
        time = dict(samples=[dict(**r,seconds=1.+idx/10) for r in timed[3:13]],median_seconds=1.+idx/10)
        block = imports.setdefault(time_file,dict(protocol_sha256=ph,selection_sha256=stable_boundary,measurements={}))
        block['measurements'][key if use_peer else tag] = time
        result['deployed_latency'][key] = dict(source=str(time_file.relative_to(base)),**time)
    for file, payload in imports.items():
        save(file, payload)
    for item in result['deployed_latency'].values():
        item['source_sha256'] = plot.digest(base/item['source'])
    pairs = [('anchored_KID_U','query_FID'),('radius_corrected_FID','query_FID'),('svd','i3')]
    pairs += [(name,ctrl) for name in winners for ctrl in ('svd','i3')]
    for a,b in pairs:
        left,right = roles[a],roles[b]
        delta = result['scores'][left]['fid']-result['scores'][right]['fid']
        values = deleted[left]-deleted[right]
        se = np.sqrt(.9*np.square(values-values.mean()).sum())
        result['contrasts'][a+'_minus_'+b] = dict(left=left,right=right,difference=delta,identical_configuration=left==right,
             delete_group_delta=values.tolist(),delete_group_se=se,approximate_t95=(delta+np.array([-1.,1.])*t.ppf(.975,9)*se).tolist())
    result['primary'] = result['contrasts']['anchored_KID_U_minus_query_FID']
    save(study/'inputs_at_execution.json',route)
    result['inputs_at_execution_sha256'] = plot.digest(study/'inputs_at_execution.json')
    return study,result


class PlotSanaRadius(unittest.TestCase):
    def test_missing_reused_local_and_corrupt_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.multiple(plot,ROOT=base,RESULTS=base/'results'):
                study,result = write_fixture(base)
                rows,contrasts,pending = [],[],[]
                plot.sana_radius2000(ZeroRealMetrics(),rows,contrasts,pending)
                self.assertEqual((len(rows),len(contrasts),len(pending)),(0,0,1))
                save(study/'confirmation.json',result)
                plot.sana_radius2000(ZeroRealMetrics(),rows,contrasts,[])
                self.assertEqual(len(rows),4)
                self.assertEqual(sum(r['method']=='svd' for r in rows),1)
                self.assertEqual([r['label'] for r in rows if r['method']=='gain'],['FID/Radius pick'])
                self.assertEqual(len(contrasts),6)
                self.assertEqual((contrasts[0]['candidate'],contrasts[0]['baseline']),('kid','gain'))
                self.assertTrue(all(r['candidate']!=r['baseline'] for r in contrasts))
                self.assertEqual(len({(r['candidate'],r['baseline']) for r in contrasts}),6)
                self.assertEqual(len({r['timing_source'] for r in rows}),2)
                # Reuse identical native baseline and I3 controls across studies once on the figure.
                parent = []
                for row in rows:
                    if row['method'] in ('svd','local'):
                        parent.append(dict(row,protocol='verification'))
                parent_delta = dict(contrasts[-1],protocol='verification',candidate='svd',baseline='local')
                merged, deltas = plot.merge_sana_display(rows+parent,contrasts+[parent_delta])
                self.assertEqual(len(merged),4)
                self.assertEqual(len(deltas),6)
                self.assertEqual((deltas[0]['candidate'],deltas[0]['baseline']),('kid','gain'))
                self.assertTrue(all(r['protocol']=='verification' for r in merged))
                changed = dict(parent[0],timing_sha256='independent timing')
                separate, _ = plot.merge_sana_display(rows+[changed,*parent[1:]],contrasts)
                self.assertEqual(len(separate),6)
                plot.render(rows+parent,contrasts+[parent_delta],base)
                self.assertGreater((base/'fid_latency.png').stat().st_size,5000)
                result['contrasts']['svd_minus_i3']['left'] = result['roles']['i3']
                save(study/'confirmation.json',result)
                with self.assertRaisesRegex(ValueError, 'contrast labels'):
                    plot.sana_radius2000(ZeroRealMetrics(),[],[],[])


if __name__=='__main__':
    unittest.main()
