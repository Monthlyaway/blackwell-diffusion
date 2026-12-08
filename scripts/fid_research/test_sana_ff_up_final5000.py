"""CPU regressions for the frozen FF-UP allocation, native routing and interruption boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

import sana_ff_up_final5000 as run
import sana_ff_up_final_gate as gate


class GateTests(unittest.TestCase):
    def test_strict_fid_and_inclusive_latency(self):
        med = dict(stock=1., selected=1.05)
        self.assertEqual(gate.disposition('negative', dict(stock=3.,selected=3.),med)['reason'],'fid400')
        self.assertTrue(gate.disposition('negative', dict(stock=3.,selected=2.),med)['promote'])
        self.assertEqual(gate.disposition('negative', dict(stock=3.,selected=2.),dict(stock=1.,selected=1.050001))['reason'],'latency400')
        self.assertFalse(gate.disposition('stock',None,None)['promote'])
        with self.assertRaises(ValueError):
            gate.disposition('negative',dict(stock=3.,selected=float('nan')),med)

    def test_closed_gate_allocates_no_ordinary_images_or_clocks(self):
        with TemporaryDirectory() as temp, patch.object(run,'prepare',return_value=([],{})), \
                patch.object(run,'gate',return_value=dict(promote=False,reason='fid400')), \
                patch.object(run,'OUT',Path(temp)), patch.object(run,'quality') as quality, \
                patch.object(run,'clocks') as clocks:
            run.freeze(Path(temp)/'decision.json',dict(promote=False,reason='fid400'))
            for stage in ('gate','quality','time'):
                run.run(stage)
            end = run.read(Path(temp)/'completion.json')
            self.assertEqual({k:end[k] for k in ('n','new_images','reused_images','timed','warmups')},
                             dict(n=0,new_images=0,reused_images=0,timed=0,warmups=0))
            quality.assert_not_called()
            clocks.assert_not_called()
            (Path(temp)/'ordinary').mkdir()
            with self.assertRaisesRegex(ValueError,'Unexpected final'):
                run.run('gate')

    def test_row_resume_requires_completed_receipt_and_untampered_bytes(self):
        row = dict(filename='example',id='example-001',seed=19)
        live = Mock()
        live.image.return_value = Image.new('RGB',(1024,1024),'navy')
        with TemporaryDirectory() as temp, patch.object(run,'OUT',Path(temp)), patch.object(run.fit,'embedding',return_value='cached'):
            p = run.image_path('selected',row,directory=Path(temp))
            p.parent.mkdir(parents=True)
            p.write_bytes(b'interrupted PNG with no row marker')
            sig = run.row_receipt(row,'selected','execution',live=live)
            self.assertEqual(sig,run.row_receipt(row,'selected','execution'))
            live.image.assert_called_once_with('selected',row,observe=True)
            with self.assertRaisesRegex(ValueError,'Unbound'):
                run.row_receipt(dict(row,seed=20),'selected','execution')
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Unbound'):
                run.row_receipt(row,'selected','execution')

    def test_clock_uses_thirteen_paired_prompts_single_then_dual_residency(self):
        rows = [dict(id=str(i),filename=str(i),seed=i) for i in range(13)]
        output = Image.new('RGB',(1024,1024),'olive')
        live = Mock(switch=None)
        live.activate.side_effect = lambda a:setattr(live,'switch',True) if a=='selected' else None
        live.image.return_value = output
        monitor = Mock()
        monitor.finish.return_value = dict(torch_peak_allocated_bytes=11,torch_peak_reserved_bytes=20,
                                           native_pool_peak_used_bytes=25,nvml_samples=9,sampled_device_used_peak_bytes=50)
        with TemporaryDirectory() as temp, patch.object(run,'OUT',Path(temp)), patch.object(run,'Deployment',return_value=live), \
                patch.object(run,'DeviceMemory',return_value=monitor), patch.object(run.torch.cuda,'synchronize'):
            out = Path(temp)
            run.freeze(out/'quality.json',dict(n=5000))
            run.freeze(out/'execution.json',dict(choice=dict(reuse=False)))
            for row in rows:
                for arm in run.ARMS:
                    path = run.image_path(arm,row,directory=out)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    run.cap.atomic_save_png(output,path)
            data = run.clocks(rows,{},replay=False)
            self.assertEqual(len(data['warmup_seconds']['selected']),3)
            self.assertEqual(data['orders'][0],['stock','selected'])
            self.assertEqual(data['orders'][1],['selected','stock'])
            self.assertEqual(live.image.call_count,26)
            self.assertEqual(run.clocks(rows,{},replay=True),data)
            self.assertEqual(live.image.call_count,26)
            path = run.image_path('selected',rows[-1],directory=out)
            run.cap.atomic_save_png(Image.new('RGB',(1024,1024),'black'),path)
            with self.assertRaisesRegex(ValueError,'Clock image diverges'):
                run.clocks(rows,{},replay=True)

    def test_per_call_observations_see_native_stock_then_packed_terminal(self):
        stock,selected = torch.nn.Identity(),torch.nn.Identity()
        live = run.Deployment.__new__(run.Deployment)
        live.stock,live.switch = stock,run.fit.TerminalNative(stock,selected)
        live.pipe = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=[stock]),
                                    scheduler=SimpleNamespace(timesteps=list(range(20)),step_index=20))
        def generate(pipe,*_):
            for _ in range(20):
                pipe.transformer.transformer_blocks[0](1)
            return 'image'
        with patch.object(run.cap,'generate_one',side_effect=generate):
            for arm in ('stock','selected','stock'):
                live.activate(arm)
                self.assertEqual(live.image(arm,{},observe=True),'image')
                self.assertFalse(stock._forward_pre_hooks or selected._forward_pre_hooks)
            live.activate('selected')
            live.switch.alternate = stock
            with self.assertRaisesRegex(ValueError,'Observed native routing'):
                live.image('selected',{},observe=True)


if __name__=='__main__':
    unittest.main()
