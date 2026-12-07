"""CPU-only checks of physical alias and original timing sample provenance."""
import copy
from unittest import TestCase,main

import pixart_prompt_gain_timing as timing


class PromptTimingTest(TestCase):
    def test_static_policy_and_validation(self):
        a=timing.study.HALF
        policy={'short':a,'long':a,'max_short_words':None}
        sel=dict(n=200,policy=policy,fid=10.,counts={a:200},queries=[dict(policy=policy,fid=10.,counts={a:200})],
                 protocol='p',physical={a:'abcd'})
        rows=[dict(prompt='test') for _ in range(800)]
        images={a:[str(i) for i in range(800)]}
        source=dict(protocol='p',physical={a:'abcd'},run='original',archives={'reference':'r'})
        valid=dict(**source,selection_sha256='selection',policy=policy,counts={a:800},n=800,
                   assignment=timing.objhash([a]*800),routed_image_hashes=timing.objhash(images[a]),fid=6.,static_fid={a:6.})
        self.assertEqual(timing.static_alias(sel,valid,'selection',rows,images,source),a)
        for bad in (dict(valid,run='other'),dict(valid,selection_sha256='new'),dict(valid,routed_image_hashes='x')):
            with self.assertRaises(ValueError):
                timing.static_alias(sel,bad,'selection',rows,images,source)
        with self.assertRaisesRegex(ValueError,'static'):
            timing.static_alias(dict(sel,policy=dict(policy,long=timing.grid.BASE)),valid,'selection',rows,images,source)

    def test_timing_reuses_unique_samples_and_validates_matched_order(self):
        rows=[dict(id=str(i),seed=i,category='cat') for i in range(800)]
        arms=[*timing.study.ARMS,timing.grid.MIXED]
        medians={a:i+1. for i,a in enumerate(arms)}
        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=sec) for r in rows[3:13]] for a,sec in medians.items()}
        clock=dict(run='run',warmup=3,timed=10,median_seconds=medians,samples=samples,order=timing.grid.timing_order(rows,arms))
        result=timing.static_timing(timing.study.HALF,rows,'run',clock,arms,medians)
        self.assertEqual(result['median_seconds']['policy'],medians[timing.study.HALF])
        self.assertNotIn('policy',result['samples'])
        self.assertEqual(result['new_timed_calls'],0)
        bad=copy.deepcopy(clock)
        bad['samples'][timing.study.HALF][0]['seed']+=1
        with self.assertRaises(ValueError):
            timing.static_timing(timing.study.HALF,rows,'run',bad,arms,medians)


if __name__=='__main__':
    main()
