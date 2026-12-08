import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sana_mjhq_channel_final5000 as final


def fixture(delta=-.2, ratio=1.05, stock=False):
    key='stock' if stock else 'raw_0.25'
    gains=[0.]*32 if stock else [-.25,.25]*16
    choice=dict(selected=key,gains=gains,scores={key:23.8})
    basic=dict(selected=key,gains=gains,fit_fid=23.8)
    if stock:
        return choice, dict(**basic,status='stock_selected',n=0,new_quality_images=0,warmups=0,timed_calls=0,promoted=False)
    quality=dict(native_stock=14.,native_selected=14.+delta,bf16_stock=13.,bf16_selected=12.)
    clock=dict(native_stock=1.,native_selected=ratio,bf16_stock=2.,bf16_selected=2.)
    result=dict(**basic,status='measured',n=400,new_quality_images=1600,warmups=12,timed_calls=40,fids=quality,median_seconds=clock,
                contrasts=dict(native_selected_minus_stock=dict(value=quality['native_selected']-quality['native_stock'])),
                **final.holdout.decision(quality,clock,1.05))
    return choice,result


class ChannelFinal5000(unittest.TestCase):
    def test_registered_fid_and_runtime_gate(self):
        self.assertTrue(final.eligibility(*fixture())['promote'])
        for case,reason in [(dict(stock=True),'stock_selected'),(dict(delta=0),'fid400'),(dict(delta=.2),'fid400'),
                            (dict(ratio=1.05000001),'latency400')]:
            route=final.eligibility(*fixture(**case))
            self.assertFalse(route['promote'])
            self.assertEqual(route['reason'],reason)
        for key,value in [('gains',[.25]*32),('n',399),('promoted',False),('timed_calls',20)]:
            choice,result=fixture()
            result[key]=value
            with self.assertRaises(ValueError):
                final.eligibility(choice,result)

    def test_closed_report_uses_zero_cost_and_rejects_candidate_artifacts(self):
        with TemporaryDirectory() as tmp, patch.object(final,'OUT',Path(tmp)):
            choice,result=fixture(stock=True)
            route=dict(**final.eligibility(choice,result),selected='stock',fit_fid=23.8)
            final.freeze(final.OUT/'decision.json',route)
            final.closed(route)
            final.publish(route)
            done=final.read(final.OUT/'completion.json')
            self.assertEqual([done[k] for k in ('n','new_final_images','warmups','new_timed_calls')],[0,0,0,0])
            self.assertIn('0 张',(final.OUT/'README.md').read_text())
            (final.OUT/'ordinary').mkdir()
            with self.assertRaisesRegex(ValueError,'Closed gate'):
                final.closed(route)

    def test_three_rows_use_two_feature_banks_and_separate_timing_receipts(self):
        with TemporaryDirectory(dir=final.ROOT) as tmp:
            root=Path(tmp)
            out=root/'study'
            donor=root/'donor'
            names=('manifest','manifest_sha256','generated','generated_sha256','reference','reference_sha256',
                   'protocol','method','fid','seconds','min_seconds','max_seconds','calls','score_source','score_sha256',
                   'fid_key','timing_source','timing_sha256','samples_key')
            archived=dict.fromkeys(names,'archived')
            archived.update(method='stock',generated_sha256='g',reference_sha256='r')
            final.freeze(donor/'completion.json',{'ok':True})
            report=dict(donor=dict(stock_completion_sha256=final.digest(donor/'completion.json'),feature_sha256=dict(stock='g',reference='r')),
                        statistics=dict(scores=dict(stock=dict(fid=18.),selected=dict(fid=17.))),
                        ordinary=dict(feature_sha256=dict(selected='s',reference='r2')))
            final.freeze(out/'quality.json',report)
            times=dict(stock=.5,selected=.51)
            final.freeze(out/'latency.json',dict(samples={k:[dict(seconds=v)]*10 for k,v in times.items()}))
            with patch.object(final,'OUT',out),patch.object(final,'DONOR',donor),patch.object(final,'release_source',return_value=archived),\
                    patch.object(final,'verify_point') as verify:
                table,rows=final.deployment_table(report,times)
            self.assertEqual(verify.call_count,2)
            parsed=list(csv.DictReader(StringIO(table)))
            self.assertEqual(len(rows),len(parsed))
            self.assertEqual([r['generated_sha256'] for r in parsed],['g','g','s'])
            self.assertEqual([r['samples_key'] for r in parsed],['archived','samples/stock','samples/selected'])
            self.assertEqual(len({(r['protocol'],r['method']) for r in rows}),3)


if __name__=='__main__':
    unittest.main()
