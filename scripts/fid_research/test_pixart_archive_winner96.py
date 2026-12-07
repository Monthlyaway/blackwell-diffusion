from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import pixart_archive_winner96 as study


class ArchiveWinnerTests(TestCase):
    def test_prepare_authenticates_disjoint_winners_before_loading_any_model(self):
        with TemporaryDirectory() as temp, patch.object(study,'OUT',Path(temp)), patch.object(study,'load_pipeline') as gpu:
            rows,registration,banks,history=study.prepare()
            gpu.assert_not_called()
            self.assertEqual(len(rows),96)
            self.assertEqual(registration['selection_candidates'],42)
            self.assertEqual(registration['speed_eligible'],31)
            self.assertEqual(set(banks),{'reference',study.IR,study.BASE})
            self.assertEqual(set(registration['known_donor_scores']),{study.IR,study.BASE})
            self.assertNotIn(study.FID,history['fid96'])
            self.assertEqual(len({v['state_fingerprint'] for v in registration['states'].values()}),3)
            self.assertEqual((registration['scoring']['device'],registration['scoring']['threads']),('cpu',4))
            self.assertEqual(registration['ordered_rows_sha256'],study.objhash(rows))

    def test_tail_bundle_fails_on_tampered_checksum(self):
        rows=study.read(study.archive.MANIFEST)
        val=study.read(study.PARENT/'validation96.json')
        with self.assertRaisesRegex(ValueError,'tail bank'):
            study.donor_banks(rows,dict(val,npz_sha256='changed'))

    def test_atomic_row_resume_and_changed_weights(self):
        with TemporaryDirectory() as tmp, patch.object(study,'OUT',Path(tmp)):
            fake=Mock()
            fake.image.return_value=Image.new('RGB',(1024,1024),'#324450')
            rows=[dict(id='x',filename='x',seed=3)]
            original,paths=study.ordinary(rows,'weights',fake)
            self.assertEqual(fake.image.call_count,1)
            self.assertEqual(study.ordinary(rows,'weights')[0],original)
            paths[0].write_bytes(b'bad PNG')
            with self.assertRaisesRegex(ValueError,'changed'):
                study.ordinary(rows,'weights')
            repaired,_=study.ordinary(rows,'weights',fake)
            self.assertEqual(original,repaired)
            self.assertEqual(fake.image.call_count,2)
            with self.assertRaisesRegex(ValueError,'another run'):
                study.ordinary(rows,'other weights',fake)

    def test_published_score_uses_one_clock_and_correct_delta(self):
        rows=[dict(id=str(i),category=str(i%10)) for i in range(96)]
        real=np.random.default_rng(416).normal(size=(96,6))
        banks={'reference':real,study.FID:real+.1,study.IR:real+.15,study.BASE:real+.2}
        scores,deleted,groups=study.archive.compare96(banks,rows)
        contrasts={a+'_minus_'+b:study.archive.contrast(scores,deleted,a,b) for a,b in
                   [(study.FID,study.IR),(study.FID,study.BASE),(study.IR,study.BASE)]}
        self.assertEqual(np.bincount(groups).tolist(),[12]*8)
        choice=contrasts[study.FID+'_minus_'+study.IR]
        self.assertLess(choice['delta'],0)
        self.assertAlmostEqual(choice['delta'],6*(.1**2-.15**2))
        with TemporaryDirectory() as tmp,patch.object(study,'OUT',Path(tmp)):
            study.publish(dict(scores=scores,contrasts=contrasts,median_seconds=dict(zip(study.ARMS,(1.1,1.2,1.3)))))
            csv=(study.OUT/'fid_latency.csv').read_text()
            self.assertIn('ImageReward32 selection',csv)
            self.assertEqual(len(csv.splitlines()),4)
            self.assertGreater((study.OUT/'fid_latency.png').stat().st_size,1000)


if __name__=='__main__':
    main()
