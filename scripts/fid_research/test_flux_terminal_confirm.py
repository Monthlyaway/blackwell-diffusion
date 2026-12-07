import unittest
from unittest.mock import Mock

from compare_flux_supervisors import label
from flux_terminal_confirm import BASE, Deployments, ROLES, qualifies, selected_point
from search_flux_gains import optimize


def fixture():
    target = (.96875, 1.0625)
    def objective(p):
        return dict(fid=10 + (p[0]-target[0])**2 + (p[1]-target[1])**2, gains=p)
    chosen, trace = optimize(objective,2,.0625,lambda *_:None)
    scores = {label(row['gains']):row['fid'] for row in trace}
    result = dict(selected=chosen, fid=scores, physical={name:'e'*64 for name in scores},
                  protocol_sha256='study',implementation_sha256='fit',manifest_sha256='rows')
    return result,dict(manifest_sha256=dict(search='rows')),dict(protocol_sha256='study',fit_implementation_sha256='fit')


class Confirmation(unittest.TestCase):
    def test_select_replays_training_queries_and_rejects_forged_winner(self):
        result,spec,rec = fixture()
        self.assertEqual(selected_point(result,spec,rec),result['selected'])
        result['selected'] = [1,1]
        with self.assertRaises(ValueError):
            selected_point(result,spec,rec)

    def test_latency_and_all_three_physical_controls(self):
        scores = {a:dict(fid=float(10+i)) for i,a in enumerate(ROLES)}
        scores['terminal']['fid']=9.
        times = {a:1. for a in ROLES}
        self.assertTrue(qualifies(scores,times))
        times['unit']=.94
        self.assertFalse(qualifies(scores,times))
        times['unit']=1.
        scores['static']['fid']=9.
        self.assertFalse(qualifies(scores,times))

    def test_ordinary_switch_restores_original_after_static_including_official_interleave(self):
        deployment = object.__new__(Deployments)
        deployment.custom, deployment.official, deployment.terminal = Mock(),Mock(),Mock()
        deployment.static, deployment.selected, deployment.custom_base = (.96875,1.), (1.,1.0625), BASE
        row = dict(id='test')
        for role in ('static','official','terminal','unit'):
            deployment.activate(role)
            deployment.image(role,row)
        self.assertEqual([c.args[0] for c in deployment.custom.apply.call_args_list],[deployment.static, BASE])
        deployment.terminal.ordinary.assert_called_once_with(row,deployment.selected)
        deployment.official.image.assert_called_once_with(row)
        with self.assertRaises(ValueError):
            deployment.image('static',row)


if __name__ == '__main__':
    unittest.main()
