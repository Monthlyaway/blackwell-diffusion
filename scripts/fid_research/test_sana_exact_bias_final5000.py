from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_exact_bias_final5000 as trial


class FinalComparison(unittest.TestCase):
    def test_three_arm_contrasts_share_groups_and_reference(self):
        rng=np.random.default_rng(917)
        x=rng.normal(size=(100,5))
        basis=np.eye(5)[0]
        banks=dict(zero=x+basis,half=x+.5*basis,released=x+.1*basis)
        stats=trial.statistics(banks,x,np.tile(np.arange(10),10))
        for name,delta in [('half_minus_zero',-.75),('half_minus_released',.24),('zero_minus_released',.99)]:
            c=stats['contrasts'][name]
            self.assertAlmostEqual(c['delta'],delta)
            np.testing.assert_allclose(c['deleted'],[delta]*10,atol=1e-9)
            np.testing.assert_allclose(c['approximate_t95'],[delta,delta],atol=1e-9)
        with self.assertRaisesRegex(ValueError,'cohorts'):
            trial.statistics({'zero':x,'half':x},x,np.tile(np.arange(10),10))

    def test_authenticate_existing_release_features_and_separate_clock(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            folder=root/'release'
            rows=[{} for _ in range(5000)]
            state='public-digest'
            score={'fid':5.,'mean_squared_distance':1.,'covariance_distance':4.}
            arrays=dict(stock=np.ones((5000,5)),reference=np.zeros((5000,5)))
            rep=dict(scores={'stock':score},feature_sha256={'stock':'feature','reference':'reference'},order_sha256='order',ordered_receipts_sha256='rows')
            plan=dict(stock_protocol_sha256='protocol',stock_decision_sha256='decision',physical={'released':state},reference_sha256='jpegs',gpu='5090',scorer={})
            trial.freeze(folder/'execution.json',dict(protocol_sha256='protocol',decision_sha256='decision',arms=['stock'],physical={'stock':state},
                         references_sha256='jpegs',gpu='5090',embeddings_sha256='text'))
            trial.freeze(folder/'latency.json',{})
            run,clock=trial.digest(folder/'execution.json'),trial.digest(folder/'latency.json')
            trial.freeze(folder/'confirmation.json',dict(decision_sha256='decision',arms=['stock'],physical={'stock':state},latency_sha256=clock,
                n=5000,run=run,feature_sha256=rep['feature_sha256'],order_sha256='order',rows_sha256='rows',statistics={'scores':{'stock':score}},median_seconds={'stock':.6}))
            trial.freeze(folder/'completion.json',dict(status='measured',unique_arms=1,n=5000,run=run,confirmation_sha256=trial.digest(folder/'confirmation.json'),latency_sha256=clock))
            marker=folder/'verified.sha256'
            marker.write_text(trial.digest(folder/'completion.json')+'  release/completion.json\n')
            with patch.object(trial,'ROOT',root),patch.object(trial.public,'OUT',folder), \
                 patch.object(trial.study,'measure',return_value=(arrays,rep)) as measure, \
                 patch.object(trial.study,'benchmark',return_value={'stock':.6}) as clock_read:
                stock,real,source=trial.released(rows,plan)
                self.assertIs(stock,arrays['stock'])
                self.assertEqual(source['clock'],'release/latency.json')
                self.assertEqual(source['embeddings_sha256'],'text')
                self.assertEqual(measure.call_args.args[-1],{})
                self.assertIsNone(clock_read.call_args.args[1])
                with self.assertRaisesRegex(ValueError,'donor'):
                    trial.released(rows,dict(plan,physical={'released':'rebuilt'}))
                marker.write_text('0  release/completion.json\n')
                with self.assertRaisesRegex(ValueError,'completion'):
                    trial.released(rows,plan)


if __name__=='__main__':
    unittest.main()
