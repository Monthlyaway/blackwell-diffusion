"""Synthetic prompts and hidden-state fixtures for the original FLUX fast T5 tokenizer."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import flux_content_mask as m


class MaskedTokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        expected = {k:m.read(m.ctx.design_path(k))['source']['official']['encoder_provenance']['sha256'] for k in m.WIDTH}
        cls.sources = {k:m.tokenizer_for(k,v) for k,v in expected.items()}

    def test_empty_literal_pad_and_width_boundary(self):
        for model,(tok,_) in self.sources.items():
            width = m.WIDTH[model]
            with self.subTest(model=model):
                empty, rec = m.tokenize(tok,'',width)
                self.assertEqual(rec['input_ids'],[tok.eos_token_id]+[tok.pad_token_id]*(width-1))
                self.assertEqual((int(empty.sum()),rec['untruncated_length'],rec['truncated']),(1,1,False))
                literal, rec = m.tokenize(tok,'<pad>',width)
                self.assertEqual(rec['input_ids'][:2],[tok.pad_token_id,tok.eos_token_id])
                self.assertEqual(literal.tolist(),[True]*2+[False]*(width-2))
                equal, rec = m.tokenize(tok,'cat '*(width-1),width)
                self.assertEqual((int(equal.sum()),rec['untruncated_length'],rec['truncated']),(width,width,False))
                long, rec = m.tokenize(tok,'cat '*width,width)
                self.assertTrue(long.all())
                self.assertEqual(rec['untruncated_length'],width+1)
                self.assertTrue(rec['truncated'])
                self.assertEqual(rec['input_ids'][-1],tok.eos_token_id)
        self.assertEqual(self.sources['dev'][1]['files'],self.sources['schnell'][1]['files'])
        with self.assertRaisesRegex(ValueError,'source T5 encoder'):
            m.tokenizer_for('dev','unregistered')

    def test_reference_pipeline_multivector_text_conversion_and_no_encoder_mask(self):
        # An isolated tokenizer instance with artificial added tokens exercises the original mixin's expansion.
        tok = m.T5TokenizerFast.from_pretrained(str(m.ctx.ROOT/self.sources['schnell'][1]['directory']),local_files_only=True)
        tok.add_tokens(['<twovec>','<twovec>_1'])
        text = 'cat <twovec>'
        mask, rec = m.tokenize(tok,text,15)
        self.assertEqual(rec['converted_prompt_sha256'],sha256(b'cat <twovec> <twovec>_1').hexdigest())
        class Capture:
            dtype = torch.bfloat16
            def __call__(self, ids, *, output_hidden_states):
                self.ids = ids.clone()
                return (torch.zeros((1,15,5),dtype=self.dtype),)
        mock = m.FluxPipeline.__new__(m.FluxPipeline)
        encoder = Capture()
        object.__setattr__(mock,'tokenizer_2',tok)
        object.__setattr__(mock,'text_encoder_2',encoder)
        object.__setattr__(mock,'tokenizer_max_length',77)
        mock._get_t5_prompt_embeds([text],max_sequence_length=15,device=torch.device('cpu'),dtype=encoder.dtype)
        self.assertEqual(encoder.ids[0].tolist(),rec['input_ids'])
        self.assertEqual(int(mask.sum()),int((encoder.ids[0] != tok.pad_token_id).sum()))
        self.assertIn(tok.convert_tokens_to_ids('<twovec>_1'),encoder.ids[0,mask].tolist())

    def test_exact_fp64_pool_and_cache_byte_binding(self):
        tok, proof = self.sources['schnell']
        row = dict(id='fixture',prompt='cat cat')
        mask, meta = m.tokenize(tok,row['prompt'],256)
        self.assertEqual(meta['valid_length'],3)
        x = torch.full((1,256,4096),8,dtype=torch.bfloat16)
        for i,v in enumerate([1,2,4]):
            x[0,i].fill_(v)
        payload = dict(prompt=row['prompt'],model='flux',encoder_provenance_sha256='fixture-encoder',
                       kwargs=dict(prompt_embeds=x,pooled_prompt_embeds=torch.zeros((1,768),dtype=torch.bfloat16)))
        with TemporaryDirectory() as tmp,patch.object(m.ctx,'ROOT',Path(tmp)),patch.object(m,'tokenizer_for',return_value=(tok,proof)):
            p = Path(tmp)/'artifacts/embeddings/flux'/(m.encoder_cache_key(row)+'.pt')
            p.parent.mkdir(parents=True)
            torch.save(payload,p)
            mean, evid = m.collect('schnell',[row],'fixture-encoder')
            one = evid['rows'][0]
            self.assertEqual(mean.dtype,np.float64)
            self.assertEqual(mean[0,0],7/3)
            self.assertNotEqual(mean[0,0],float(x[0,mask].float().mean(0)[0]))
            self.assertEqual(one['cache_sha256'],m.digest(p))
            self.assertEqual(evid['full_mean_sha256'],m.ctx.array_hash(np.full((1,4096),(253*8+7)/256)))
            self.assertEqual(evid['pooled_sha256'],m.ctx.array_hash(mean))
            self.assertEqual(one['t5_bf16_sha256'],sha256(x.view(torch.uint16).numpy().tobytes()).hexdigest())
            _, again = m.collect('schnell',[row],'fixture-encoder')
            self.assertEqual(again,evid)
            x[0,-1,0] = 16
            torch.save(payload,p)
            same, altered = m.collect('schnell',[row],'fixture-encoder')
            np.testing.assert_array_equal(mean,same)
            self.assertNotEqual(evid['full_mean_sha256'],altered['full_mean_sha256'])
            self.assertNotEqual(one['t5_bf16_sha256'],altered['rows'][0]['t5_bf16_sha256'])
            self.assertNotEqual(one['cache_sha256'],altered['rows'][0]['cache_sha256'])
            payload['prompt'] = 'different'
            torch.save(payload,p)
            with self.assertRaisesRegex(ValueError,'Cached T5'):
                m.collect('schnell',[row],'fixture-encoder')


if __name__ == '__main__':
    unittest.main()
