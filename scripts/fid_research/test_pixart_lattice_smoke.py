import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import pixart_lattice_smoke as smoke


class SmokeGateTest(unittest.TestCase):
    raw={'bw_rank32_lattice':252,'native::quantize_w4a4_fuse_lora_kernel<false,true>':28,
         '_project':28,'native::gemm_w4a4_fp4_kernel<BF16>':280}

    def test_kernel_counts_reject_missing_down_or_wrong_gemm(self):
        for wrong in ({**self.raw,'_project':27},{**self.raw,'bw_rank32_plain':1},{**self.raw,'gemm_w4a4_kernel':1}):
            with self.assertRaisesRegex(ValueError,'native GPU events'):
                smoke.kernel_counts([k for k,n in wrong.items() for _ in range(n)])

    def gate(self,ratio,different_pixel=False,alter_timing=False):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            out=root/'study'
            with patch.multiple(smoke,ROOT=root,OUT=out):
                out.mkdir()
                smoke.store(out/'protocol.json',{})
                smoke.store(out/'implementation.json',{})
                run=smoke.sha(out/'implementation.json')
                rows=[dict(id=f'q:{i}',filename=f'row{i}',seed=55+i) for i in range(16)]
                names=[k for k,n in self.raw.items() for _ in range(n)]
                for s in ('a','b'):
                    folder=out/'attempts'/s
                    folder.mkdir(parents=True)
                    images=[]
                    for i,r in enumerate(rows[8:]):
                        order=list(smoke.MODES[i%3:]+smoke.MODES[:i%3])
                        if s=='b': order.reverse()
                        rec=dict(id=r['id'],seed=r['seed'],order=order,pngs={})
                        for m in order:
                            new=bool(different_pixel and i==1 and m=='hybrid' and s=='b')
                            p=folder/(r['filename']+'-'+m+'.png')
                            source=root/('white.png' if new else 'black.png')
                            im=Image.new('RGB',(1024,1024),'white' if new else 'black')
                            if not source.exists(): im.save(source)
                            os.link(source,p)
                            rec['pngs'][m]=dict(file=str(p.relative_to(root)),sha256=smoke.sha(p),
                                                rgb=hashlib.sha256(im.tobytes()).hexdigest())
                        images.append(rec)
                    data=dict(stage=s,process={'pid':s},attempt=s,run=run,images=images,timing=None)
                    if s=='a':
                        smoke.store(folder/'trace_events.json',self.raw)
                        smoke.store(folder/'tiles/probe.json',dict(repeats=8))
                        data.update(trace_sha256=smoke.sha(folder/'trace_events.json'),
                                    trace=smoke.kernel_counts(names),tiles={'probe':{'repeats':8}})
                    else:
                        order=smoke.kv.timing_order(rows,list(smoke.MODES))
                        med=dict(release=1.,plain=1.,hybrid=ratio)
                        samples={m:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in rows[3:13]] for m,v in med.items()}
                        if alter_timing: samples['hybrid'][3]['seed']+=1
                        path=folder/'latency.json'
                        smoke.store(path,dict(run=run,warmup=3,timed=10,samples=samples,order=order,median_seconds=med))
                        data['timing']=dict(file=str(path.relative_to(root)),sha256=smoke.sha(path))
                    smoke.store(out/(s+'.json'),data)
                smoke.verify(rows,dict(probes=['probe']))
                return smoke.read(out/'completion.json')

    def test_paired_gate(self):
        self.assertTrue(self.gate(1.05)['advance'])
        self.assertFalse(self.gate(1.050001)['advance'])
        self.assertFalse(self.gate(1.04,different_pixel=True)['advance'])
        with self.assertRaisesRegex(ValueError,'timing'):
            self.gate(1.04,alter_timing=True)
