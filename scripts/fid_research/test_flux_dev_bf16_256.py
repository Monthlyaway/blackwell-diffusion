"""CPU fixture for BF16 image resume, matched FID uncertainty and shared-panel reporting."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import flux_dev_bf16_256 as study
import plot_deployment_summary as summary
import plot_fid_latency as plot
import plot_flux_dev_bf16_256 as reader


class Evaluation:
    def __init__(self,device,batch_size):
        pass

    def fid_features(self,paths):
        result=np.zeros((len(paths),2048),np.float32)
        for i,path in enumerate(paths):
            with Image.open(path) as image:
                result[i,0]=image.getpixel((0,0))[0]
        return result


class Pipeline:
    calls=0

    def activate(self,arm):
        assert arm=='bf16'

    def image(self,arm,row):
        Pipeline.calls+=1
        return Image.new('RGB',(1024,1024),(int(row['filename']),0,0))


class MatchedBF16(unittest.TestCase):
    def test_resume_validation_and_shared_marker(self):
        with TemporaryDirectory() as tmp, ExitStack() as st:
            base=Path(tmp)
            actual=base/'results/flux_dev/bf16_confirm256_v1'
            source=actual.parent/'direct_fid_gains_v1'
            st.enter_context(patch.multiple(study,OUT=actual,SOURCE=source,BF16Pipeline=Pipeline,ImageEvaluator=Evaluation))
            st.enter_context(patch.multiple(plot,ROOT=base,RESULTS=base/'results'))
            search=[dict(id=f'time{i}',seed=i,filename=str(i),category='timing') for i in range(13)]
            rows=[dict(id=f'r{i}',seed=i+100,filename=str(i),category='fixture') for i in range(16)]
            emb=base/'emb'
            emb.write_bytes(b'fixture')
            st.enter_context(patch.multiple(study.flux_dev,encode_rows=lambda _:None,embedding_path=lambda _:emb))
            st.enter_context(patch.multiple(study.native,exclusive=lambda:None))
            st.enter_context(patch.multiple(study.images,exclusive=lambda:None))
            st.enter_context(patch.multiple(study.torch.cuda,get_device_name=lambda:'5090 fixture',get_device_capability=lambda:(12,0),
                                           synchronize=lambda:None,empty_cache=lambda:None))
            dev=dict(gpu='5090 fixture',capability=[12,0],torch_cuda=study.torch.version.cuda,cudnn=study.torch.backends.cudnn.version())
            study.save(source/'device.json',dev)
            orig=dict(feature_policy=dict(extractor_sha256=study.digest(study.DEFAULT_ASSETS/'inception-2015-12-05.pt'),batch_size=8,
                                          blas_thread_environment={}),steps=50,package_versions={},base_component_hashes={},
                      generator_tf32=dict(matmul=False,cudnn=True))
            plan=dict(manifest='one-matched-manifest')
            study.save(actual/'protocol.json',plan)
            real=np.zeros((len(rows),2048),np.float32)
            official=real.copy()
            official[:,0]=np.arange(len(rows))+1
            src=dict(official_seconds=1.,official_score=study.fid_terms(official,real),ref_sha256='reference')
            st.enter_context(patch.object(study,'verified_native',return_value=(real,official,src)))
            st.enter_context(patch.object(study,'protocol',return_value=(orig,search,rows,plan)))
            pending=[]
            self.assertIsNone(reader.collect(plot,[],[],pending))
            self.assertEqual(len(pending),1)
            Pipeline.calls=0
            study.measure(orig,search,rows)
            self.assertEqual(Pipeline.calls,len(rows)+13)
            study.measure(orig,search,rows)
            self.assertEqual(Pipeline.calls,len(rows)+13)
            done=study.validate(orig,search,rows,plan)
            self.assertGreater(done['official_minus_bf16']['full']['difference'],0)
            study.save(actual/'completion.json',done)
            native=dict(model='flux_dev',protocol='confirmation',method='official',fid=src['official_score']['fid'],
                        seconds=1.,count=len(rows),quality_manifest_sha256=plan['manifest'])
            points,intervals=[native],[]
            reader.collect(plot,points,intervals,[])
            self.assertEqual(len(points),2)
            self.assertEqual(intervals[0]['baseline'],'bf16')
            self.assertEqual(points[1]['calls'],10)
            self.assertTrue(reader.notes(done))
            # Same real 256-row cohort is mandatory when aliasing this reference to a pooled panel.
            original=dict(points[1],count=256)
            pooled=dict(original,method='unit',style='official',protocol=reader.POOLED)
            points=[original,pooled]
            panel=summary.panel_rows(points,'flux_dev')
            self.assertEqual([r['method'] for r in panel],['unit','bf16'])
            self.assertEqual(len(points),2)
            final=dict(pooled,protocol='flux_dev_pooled5000',count=5000)
            self.assertEqual(summary.panel_rows(points+[final],'flux_dev'),[final])
            with self.assertRaisesRegex(ValueError,'cohort'):
                reader.shared_rows(points,'flux_dev',reader.POOLED,[dict(pooled,ids_sha256='changed')])
            with self.assertRaisesRegex(ValueError,'reference'):
                reader.shared_rows(points,'flux_dev',reader.POOLED,[dict(pooled,parameters_json=json.dumps({'reference_sha256':'other'}))])
            (actual/'images/bf16/1.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'receipt'):
                study.validate(orig,search,rows,plan)


if __name__=='__main__':
    unittest.main()
