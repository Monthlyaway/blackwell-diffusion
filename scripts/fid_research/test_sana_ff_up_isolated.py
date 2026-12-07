import json
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import sana_ff_up_isolated as run


class CaptureTests(unittest.TestCase):
    def test_trusted_inventory_and_orphan_files(self):
        row=dict(id='p',filename='p',seed=31)
        with TemporaryDirectory() as d:
            root=Path(d)
            state,png,marker=[root/name for name in ('state','a.png','row.json')]
            state.write_bytes(b'encoded native inputs')
            with Image.new('RGB',(1024,1024)) as im:
                im.save(png)
                rgb=run.study.cap.rgb_hash(im)
            with patch.object(run.study,'paths',return_value=(state,png,marker)),\
                 patch.object(run.study,'embedding',return_value='encoder'):
                self.assertEqual(run.inventory([row],'fma'),[None])
                rec=dict(protocol=run.PROTOCOL,id=row['id'],seed=row['seed'],embedding='encoder',
                         trace=dict(mode='fma',native_calls=20,exact={k:True for k in run.EXACT},stock_rgb=rgb),
                         state=run.digest(state),png=run.digest(png))
                marker.write_text(json.dumps(rec))
                self.assertEqual(run.inventory([row],'fma'),[run.digest(marker)])
                with self.assertRaisesRegex(ValueError,'Duplicate'):
                    run.inventory([row,row],'fma')
                with self.assertRaisesRegex(ValueError,'provenance'):
                    run.inventory([dict(row,seed=32)],'fma')
                rec['trace']['exact']['rgb']=1
                marker.write_text(json.dumps(rec))
                with self.assertRaisesRegex(ValueError,'provenance'):
                    run.inventory([row],'fma')
                rec['trace']['exact']['rgb']=True
                marker.write_text(json.dumps(rec))
                state.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'state'):
                    run.inventory([row],'fma')

    def test_resume_keeps_a_prefix_and_a_certified_later_row(self):
        rows=[dict(id=str(i)) for i in range(4)]
        calls=[]
        with patch.object(run,'validated',side_effect=lambda row,mode:row['id']+'x'):
            values=run.complete_missing(rows,'fma',['0x',None,'2x',None],calls.append)
        self.assertEqual(calls,[1,3])
        self.assertEqual(values,['0x','1x','2x','3x'])

    def test_worker_failure_or_missing_receipt_stops_before_following_rows(self):
        rows=[dict(id='one'),dict(id='two')]
        calls=[]
        def killed(i):
            calls.append(i)
            raise CalledProcessError(-9,'worker')
        with self.assertRaises(CalledProcessError):
            run.complete_missing(rows,'fma',[None,None],killed)
        self.assertEqual(calls,[0])
        calls.clear()
        with patch.object(run,'validated',return_value=None),self.assertRaisesRegex(ValueError,'without committing'):
            run.complete_missing(rows,'fma',[None,None],calls.append)
        self.assertEqual(calls,[0])

    def test_original_certificate_survives_restart_and_binds_contents(self):
        rows=[dict(id='one'),dict(id='two')]
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'smoke.json').write_text('{}')
            (root/'train120.json').write_text('[]')
            with patch.object(run,'OUT',root),patch.object(run.study.cap,'OUT',root):
                run.preserve_start(rows,['aa',None])
                run.preserve_start(rows,['aa','bb'])
                self.assertEqual(run.read(root/'isolated_start.json')['original_rows'],{'one':'aa'})
                with self.assertRaisesRegex(ValueError,'Previously certified'):
                    run.preserve_start(rows,['cc','bb'])
                with self.assertRaisesRegex(ValueError,'Missing certified'):
                    run.capture_receipt([{'id':str(i)} for i in range(120)],'fma',['x']*119+[None])


if __name__=='__main__':
    unittest.main()
