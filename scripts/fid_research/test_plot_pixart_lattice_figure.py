"""Synthetic-only figure and source exports for distinct, shared and all-baseline selections."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np

import pixart_lattice_fid_statistics as stats
import plot_pixart_lattice_figure as chart


def fixture(release='half_keys_values', hybrid='keys'):
    roles, physical = stats.factorial(release,hybrid)
    populations, rows = {}, []
    for i,(method,(backend,candidate)) in enumerate(physical.items()):
        center=50.+i*.013
        seconds=1.45+i*.004
        sample=center+np.r_[0,np.linspace(-.02,.02,10)*(i+1)]
        populations[method]=sample
        lo,hi=stats.summarize(sample)['approximate_t95']
        aliases=[k for k,v in roles[backend].items() if v==method]
        rows.append(dict(model='pixart',protocol=chart.PANEL,count=400,method=method,label=candidate,backend=backend,
                         candidate=candidate,roles=aliases,state_sha256=method+'-state',fid=center,fid_t95_lo=lo,fid_t95_hi=hi,
                         seconds=seconds,min_seconds=seconds-.004,max_seconds=seconds+.008,calls=10,feature_path=method,
                         feature_sha256=method+'-features',score_source='s.json',score_sha256='s',timing_source='t.json',
                         timing_sha256='t',quality_manifest_sha256='m',reference_path='real.npz',reference_sha256='real',
                         selection_source='select.json',selection_sha256='select'))
    return dict(rows=rows,release_winner=release,hybrid_winner=hybrid,roles=roles,
                search_fids={b:{k:100.+i for i,k in enumerate(chart.WEIGHTS)} for b in stats.BACKENDS},
                contrasts=stats.contrasts(populations,roles))


class LatticeFigure(unittest.TestCase):
    def test_all_deployments_and_all_registered_contrasts(self):
        for release,hybrid,n in [('half_keys_values','keys',6),('half_keys_values','half_keys_values',4),('svd32','svd32',2)]:
            with self.subTest(release=release,hybrid=hybrid),TemporaryDirectory() as tmp:
                report=fixture(release,hybrid)
                chart.render(report,Path(tmp))
                files=set(p.name for p in Path(tmp).iterdir())
                self.assertEqual(files,{'pixart_lattice_fid400.png','pixart_lattice_fid400.pdf',
                                        'pixart_lattice_fid400.csv','pixart_lattice_contrasts400.csv'})
                self.assertTrue((Path(tmp)/'pixart_lattice_fid400.png').read_bytes().startswith(b'\x89PNG'))
                self.assertTrue((Path(tmp)/'pixart_lattice_fid400.pdf').read_bytes().startswith(b'%PDF'))
                with (Path(tmp)/'pixart_lattice_fid400.csv').open() as f:
                    points=list(csv.DictReader(f))
                self.assertEqual(len(points),n)
                self.assertEqual([p['method'] for p in points],[p['method'] for p in report['rows']])
                for got,want in zip(points,report['rows']):
                    self.assertEqual(json.loads(got['roles']),want['roles'])
                    self.assertEqual(got['state_sha256'],want['state_sha256'])
                    self.assertEqual((got['calls'],got['feature_path']),('10',want['feature_path']))
                terms=stats.contrast_definitions(report['roles'])
                with (Path(tmp)/'pixart_lattice_contrasts400.csv').open() as f:
                    comparisons=list(csv.DictReader(f))
                self.assertEqual(len(comparisons),11)
                for c in comparisons:
                    name=c['contrast']
                    self.assertEqual(json.loads(c['terms']),[list(term) for term in terms[name]])
                    self.assertEqual(json.loads(c['coefficients']),report['contrasts'][name]['coefficients'])
                    self.assertEqual([float(c[k]) for k in ('t95_lo','t95_hi')],report['contrasts'][name]['approximate_t95'])
                    self.assertEqual(c['score_sha256'],'s')

    def test_labels_and_matching_sources(self):
        report=fixture()
        points, contrasts = chart.assemble(report)
        fig=chart.figure(points,contrasts)
        try:
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            labels=list(chart.contrast_labels().values())
            boxes=[t.get_window_extent(renderer) for t in fig.texts if t.get_text() in labels]
            self.assertEqual(len(boxes),11)
            for i,b in enumerate(boxes):
                self.assertTrue(all(not b.overlaps(o) for o in boxes[i+1:]))
                self.assertLess(b.x1,fig.axes[1].get_window_extent(renderer).x0)
        finally:
            plt.close(fig)
        report['rows'][0]['timing_sha256']='other-clock'
        with self.assertRaisesRegex(ValueError,'timing_sha256'):
            chart.assemble(report)
        report=fixture('svd32','svd32')
        item=report['contrasts']['hybrid_hybrid_selection_minus_release_selection']
        item['approximate_t95']=[-1,1]
        with self.assertRaisesRegex(ValueError,'Contrast disagrees'):
            chart.assemble(report)


if __name__=='__main__':
    unittest.main()
