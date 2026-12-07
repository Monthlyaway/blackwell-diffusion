"""Compare the stock Nunchaku dev and schnell deployments on their shared 256 prompt/seed pairs."""
import numpy as np

import flux_dev_final5000 as dev
from compare_flux_supervisors import BASE, label, read, read_feature, row_hash
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import ROOT, digest, fid_terms


def run():
    rows = read(ROOT/'artifacts/data/search_confirm256.json')
    timed = read(ROOT/'artifacts/data/search.json')
    data, references, sources, seconds, quality = {}, {}, {}, {}, {}
    for model, steps, guidance, text_length in [('flux_dev', 50, 3.5, 512), ('flux', 4, 0., 256)]:
        root = ROOT/'results'/model/'direct_fid_gains_v1'
        design = read(root/'design.json')
        if (design['confirm']['count'] != len(rows) or len(rows) != 256
                or design['confirm']['selected_rows_sha256'] != row_hash(rows)
                or design['search']['selected_rows_sha256'] != row_hash(timed)):
            raise ValueError('Mismatched generation or timing prompts')
        folder = root/'official/confirm'/label(BASE)
        cfg, score = read(folder/'config.json'), read(folder/'fid.json')
        if (score != read(root/'confirmation.json')['controls']['official'] or score['gains'] != list(BASE)
                or cfg['gains'] != list(BASE) or cfg['model'] != model or cfg['control'] != 'official'
                or cfg['design_sha256'] != digest(root/'design.json') or read(folder/'manifest.json') != rows
                or [cfg[k] for k in ('denoising_steps','guidance','max_sequence_length','resolution','generation_batch_size')]
                != [steps, guidance, text_length, 1024, 1]):
            raise ValueError('Unexpected official deployment identity')
        ref, refsha = dev.reference(root, design, 'confirm', rows)
        bank, info = read_feature(folder/'features.npz', rows, score['features_sha256'],
                                  dict(design['feature_policy'], config_sha256=digest(folder/'config.json')))
        if (score['ref_features_sha256'] != refsha or len(info['image_hashes']) != 256
                or info['image_hashes'] != [digest(folder/'images'/(r['filename']+'.png')) for r in rows]):
            raise ValueError('Scored image or reference changed')
        quality[model] = fid_terms(bank, ref)['fid']
        if abs(quality[model] - score['fid']) > 1.e-7:
            raise ValueError('Official FID did not reproduce')
        times = read(root/'latency.json')['measurements']['official']['baseline']
        seconds[model] = dev.timing_value(times, BASE, timed)
        references[model] = ref
        data[model] = bank
        sources[model] = dict(reference=refsha, features=score['features_sha256'],
                              deployment=digest(folder/'config.json'), latency=digest(root/'latency.json'),
                              steps=steps, guidance=guidance, text_length=text_length)
    if sources['flux']['reference'] != sources['flux_dev']['reference'] or not np.array_equal(*references.values()):
        raise ValueError('Models must share the identical scored reference bank')
    paired = paired_sensitivity(data['flux_dev'], data['flux'], references['flux'], 8, 20261207)
    result = dict(n=len(rows), sources=sources, fid=quality, median_seconds=seconds,
                  latency_ratio_dev_over_schnell=seconds['flux_dev']/seconds['flux'],
                  paired_dev_minus_schnell=paired, new_images=0,
                  interpretation='Two stock NVFP4 deployments with different checkpoints, step counts, text lengths '
                                 'and guidance. Fixed-seed prompt comparison; each median is from its own session.')
    store_result(ROOT/'results/flux_dev/official_pair256.json', result)
    return result


if __name__ == '__main__':
    result = run()
    print(result['paired_dev_minus_schnell']['full'], result['paired_dev_minus_schnell']['approximate_t95'])
