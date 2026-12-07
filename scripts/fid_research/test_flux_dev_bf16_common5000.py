"""CPU-only regression fixtures for restarting the 50-step endpoint and authenticating its common bank."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import flux_dev_bf16_common5000 as study
from search_fid_features import fid_terms

verify_installed = study.validate_live_model


class FakeEvaluator:
    def __init__(self, **kwargs):
        pass

    def fid_features(self, paths):
        bank = np.zeros((len(paths),2048),dtype=np.float32)
        for idx,path in enumerate(paths):
            with Image.open(path) as image:
                bank[idx,0] = image.getpixel((0,0))[0]
        return bank


class FakePipeline:
    calls = 0
    stop_after = None

    def __init__(self):
        self.pipe = object()

    def activate(self, arm):
        if arm != study.BF16:
            raise ValueError(arm)

    def image(self, arm, row):
        if self.stop_after is not None and self.calls >= self.stop_after:
            raise RuntimeError('Fixture interruption')
        type(self).calls += 1
        return Image.new('RGB',(1024,1024),(row['seed'] % 256,0,0))


class FullBF16(unittest.TestCase):
    def setUp(self):
        self.st = ExitStack()
        self.addCleanup(self.st.close)
        self.base = Path(self.st.enter_context(TemporaryDirectory()))
        self.out = self.base/'results/flux_dev/common_bf16_final5000_v1'
        self.pix = self.base/'results/pixart/masked_kv_final5000_v1'
        self.common = self.base/'results/fid_protocol/unified_native_final5000'
        self.out.mkdir(parents=True)
        ref = self.base/'src/blackwell_quant/evaluation.py'
        ref.parent.mkdir(parents=True)
        ref.write_text('fixture scorer')
        self.st.enter_context(patch.multiple(study,ROOT=self.base,OUT=self.out,PIXART=self.pix,COMMON=self.common,SCORER=ref))
        self.rows=[]
        for i in range(4):
            image_path=self.base/(str(i)+'.jpg')
            Image.new('RGB',(12,12),(i,0,0)).save(image_path)
            self.rows.append(dict(id='dev'+str(i),filename=str(i),seed=i,category='fixture',reference_image=str(image_path)))
        self.timed=[dict(id='time'+str(i),filename='t'+str(i),seed=i+101,category='timing') for i in range(13)]
        scorer=dict(batch_size=8,mode='clean',tf32=False,device='cuda',extractor_sha256=study.digest(ref),
                    blas_thread_environment={})
        self.device=dict(gpu='RTX 5090 fixture',capability=[12,0],torch_cuda=study.torch.version.cuda,
                         cudnn=study.torch.backends.cudnn.version())
        self.plan=dict(panel_sha256='manifest',device=self.device,scorer=scorer,physical=dict(
            transformer_sha256={},base_components={}), generator_tf32=dict(matmul=False,cudnn=True))
        self.st.enter_context(patch.object(study,'inputs',return_value=(self.rows,self.timed,self.plan)))
        self.st.enter_context(patch.object(study.flux_dev,'embedding_path',return_value=ref))
        self.st.enter_context(patch.object(study.flux_dev,'encode_rows',return_value=None))
        self.st.enter_context(patch.object(study.images,'exclusive',return_value=None))
        self.st.enter_context(patch.multiple(study.torch.cuda,get_device_name=lambda:self.device['gpu'],
             get_device_capability=lambda:(12,0),synchronize=lambda:None,empty_cache=lambda:None))
        self.st.enter_context(patch.multiple(study,BF16Pipeline=FakePipeline,ImageEvaluator=FakeEvaluator))
        self.st.enter_context(patch.object(study,'validate_live_model',return_value=None))
        self.st.enter_context(patch.object(study,'gaussian_scores',side_effect=lambda banks,real,rows:
            {k:fid_terms(g[rows],real[rows]) for k,g in banks.items()}))
        FakePipeline.calls, FakePipeline.stop_after=0,None

    def canonical(self):
        paths=[Path(r['reference_image']) for r in self.rows]
        hashes=[study.digest(p) for p in paths]
        study.save(self.common/'reference_inputs.json',dict(ordered_jpeg_sha256=study.images.objhash(hashes)))
        policy=dict(mode='clean',tf32=False,batch_size=8,device='cuda',
                    extractor_sha256=study.digest(self.base/'src/blackwell_quant/evaluation.py'),
                    weights=self.plan['scorer']['extractor_sha256'])
        study.save(self.pix/'protocol.json',dict(final_manifest_sha256='manifest',scorer=policy))
        study.save(self.common/'protocol.json',dict(files=dict(pixart=study.path_info(self.pix/'protocol.json'))))
        study.save(self.pix/'execution.json',dict(protocol_sha256=study.digest(self.pix/'protocol.json')))
        run=study.digest(self.pix/'execution.json')
        path=self.pix/'ordinary/features/reference.npz'
        study.cache_features(path,FakeEvaluator(),self.rows,paths,policy,
                             dict(source='reference',run=run,ordered_receipts_sha256='pix receipts'))
        study.save(self.pix/'confirmation.json',dict(n=len(paths),run=run,feature_sha256=dict(reference=study.digest(path)),
                   ordered_receipts_sha256='pix receipts'))
        study.save(self.pix/'completion.json',dict(n=len(paths),run=run,status='measured',
                   confirmation_sha256=study.digest(self.pix/'confirmation.json')))
        return path

    def test_interrupted_generation_reuses_rows_and_seals_once(self):
        self.canonical()
        study.run_stage('register')
        FakePipeline.stop_after=2
        with self.assertRaisesRegex(RuntimeError,'interruption'):
            study.run_stage('run')
        self.assertEqual(len(list((self.out/'rows').glob('*.json'))),2)
        self.assertFalse((self.out/'completion.json').exists())
        with self.assertRaises(ValueError):
            study.run_stage('verify')
        self.assertFalse((self.out/'verified.sha256').exists())
        FakePipeline.stop_after=None
        study.run_stage('run')
        study.run_stage('verify')
        study.run_stage('run')
        self.assertEqual(FakePipeline.calls,len(self.rows)+13)
        p=self.out/'completion.json'
        result=study.read(p)
        self.assertEqual(result['real_matrix_sha256'],result['reference']['matrix_sha256'])
        self.assertEqual(result['physical'],self.plan['physical'])
        self.assertEqual(result['real_matrix_dtype'],'float32')
        self.assertEqual(study.digest(self.base/result['feature_path']),result['features_sha256'])
        self.assertEqual(study.digest(self.base/result['timing_source']),result['timing_sha256'])
        self.assertEqual((self.out/'verified.sha256').read_text(),study.digest(p)+'  '+str(p.relative_to(self.base))+'\n')
        (self.out/'images/bf16/1.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'receipt'):
            study.run_stage('verify')

    def test_timing_and_completion_tampering(self):
        self.canonical()
        study.run_stage('register')
        study.run_stage('run')
        path=self.out/'completion.json'
        done=study.read(path)
        study.save(path,dict(done,fid=done['fid']+.25))
        with self.assertRaisesRegex(ValueError,'completion'):
            study.run_stage('verify')
        study.save(path,done)
        clock=study.read(self.out/'latency.json')
        clock['samples']['bf16'][1]['seed']+=1
        study.save(self.out/'latency.json',clock)
        with self.assertRaises(ValueError):
            study.run_stage('verify')
        self.assertFalse((self.out/'verified.sha256').exists())

    def test_reference_requires_completed_source_and_original_jpegs(self):
        path=self.canonical()
        end=self.pix/'completion.json'
        original=study.read(end)
        end.unlink()
        with self.assertRaises(FileNotFoundError):
            study.canonical_reference(self.rows,self.plan)
        study.save(end,original)
        with np.load(path) as f:
            real,_=study.canonical_reference(self.rows,self.plan)
            np.testing.assert_array_equal(real,f['features'])
        Path(self.rows[1]['reference_image']).write_bytes(b'changed jpeg')
        with self.assertRaisesRegex(ValueError,'ordered JPEG'):
            study.canonical_reference(self.rows,self.plan)

    def test_bf16_requires_original_scheduler_and_transformer_dtype(self):
        class FluxTransformer2DModel(study.torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=study.torch.nn.Parameter(study.torch.ones(2,dtype=study.torch.bfloat16))
                self.config=SimpleNamespace(guidance_embeds=True)
                self.transformer_blocks=[None]*19
                self.single_transformer_blocks=[None]*38

        class FlowMatchEulerDiscreteScheduler:
            config=SimpleNamespace(shift=3.0,use_dynamic_shifting=True)

        pipe=SimpleNamespace(transformer=FluxTransformer2DModel(),scheduler=FlowMatchEulerDiscreteScheduler(),
                             _dev_encoder_sha256='dev-512')
        plan=dict(physical=dict(scheduler='FlowMatchEulerDiscreteScheduler',encoder='dev-512'))
        verify_installed(pipe,plan)
        pipe.transformer.float()
        with self.assertRaisesRegex(ValueError,'full BF16'):
            verify_installed(pipe,plan)
        pipe.transformer.bfloat16()
        pipe.scheduler.config.use_dynamic_shifting=False
        with self.assertRaisesRegex(ValueError,'full BF16'):
            verify_installed(pipe,plan)


if __name__=='__main__':
    unittest.main()
