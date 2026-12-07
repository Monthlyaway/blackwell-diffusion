"""Regression checks for leakage by real JPEG bytes and stable conditioning identities."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

import sana_public_velocity_panels as panels


class VelocityPanelTests(unittest.TestCase):
    def test_byte_duplicate_and_normalized_prompt_collisions(self):
        a = {'id':'mjhq:a','filename':'a','prompt':'Cat, CAT', 'seed':4}
        b = {'id':'mjhq:b','filename':'b','prompt':'  other! ', 'seed':4}
        base = panels.identities([a], ['abc'])
        self.assertFalse(any(panels.no_overlap(base,panels.identities([b],['def']),'search/confirm').values()))
        for changed, image in [(b,'abc'),(b|{'prompt':' CAT cat  '},'def'),(b|{'id':'mjhq:a'},'def')]:
            with self.assertRaisesRegex(ValueError,'overlap'):
                panels.no_overlap(base,panels.identities([changed],[image]),'search/confirm')

    def test_exact_local_and_archive_comparison(self):
        with TemporaryDirectory() as temp, patch.object(panels,'DATA',Path(temp)):
            data=Path(temp)
            image=data/'mjhq_images/art/a.jpg'
            image.parent.mkdir(parents=True)
            row=dict(id='mjhq:a',filename='a',category='art',source='MJHQ-30K',reference_image=str(image))
            with ZipFile(data/'images.zip','w') as bundle:
                bundle.writestr('art/a.jpg',b'original JPEG')
            with ZipFile(data/'images.zip') as bundle:
                self.assertEqual(len(panels.jpeg_hashes([row],bundle,deployed=False)),1)
                with self.assertRaisesRegex(ValueError,'Local JPEG'):
                    panels.jpeg_hashes([row],bundle,deployed=True)
                image.write_bytes(b'original JPEG')
                self.assertEqual(len(panels.jpeg_hashes([row],bundle,deployed=True)),1)
                image.write_bytes(b'same name, changed content')
                with self.assertRaisesRegex(ValueError,'Local JPEG'):
                    panels.jpeg_hashes([row],bundle,deployed=True)

    def test_missing_embedding_does_not_encode_in_cpu_reader(self):
        with TemporaryDirectory() as temp, patch.object(panels,'CACHE',Path(temp)), \
                patch.object(panels,'encoder',return_value={'sha256':'parent'}),patch.object(panels,'encode_manifest') as encoder:
            row=dict(id='test',prompt='A cat.')
            with self.assertRaises(FileNotFoundError):
                panels.embeddings([row])
            encoder.assert_not_called()
            target=panels.CACHE/(panels.encoder_cache_key(row)+'.pt')
            item=dict(prompt=row['prompt'],model='sana',encoder_provenance_sha256='parent',
                      kwargs={k:torch.zeros((1,300,2304),dtype=torch.bfloat16) if k.endswith('embeds')
                              else torch.ones((1,300),dtype=torch.int64)
                              for k in ('prompt_embeds','negative_prompt_embeds','prompt_attention_mask','negative_prompt_attention_mask')})
            torch.save(item,target)
            self.assertEqual(panels.embeddings([row]),panels.objhash([panels.digest(target)]))
            torch.save(item|{'encoder_provenance_sha256':'wrong'},target)
            with self.assertRaisesRegex(ValueError,'Unmatched'):
                panels.embeddings([row])
            encoder.assert_not_called()


if __name__ == '__main__':
    unittest.main()
