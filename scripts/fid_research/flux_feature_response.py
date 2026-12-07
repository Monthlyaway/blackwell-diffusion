"""Test first-round native FLUX central differences on four held-out gain settings."""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from compare_flux_supervisors import POINTS, ROOT, SEARCH, label, read, read_feature, row_hash
from search_flux_gains import BASE, digest, fid_terms, load_manifest, save


RUN = ROOT / 'results/flux/direct_fid_gains_v1'
OUT = ROOT / 'results/flux/local_feature_response_v1'


def read_inputs():
    design = read(RUN/'design.json')
    rows = load_manifest(SEARCH)
    first, second = (read(RUN/f'rounds/{i}.json') for i in (0,1))
    r0, r1 = (r['realized_search_scores'] for r in (first, second))
    step = design['initial_step']
    if (tuple(s['gains'] for s in r0) != tuple(list(p) for p in POINTS) or first['selected'] != list(POINTS[1])
            or (first['iteration'],first['radius'],first['incumbent']) != (0,step,list(BASE))
            or first['selected'] != second['incumbent'] or (second['iteration'],second['radius']) != (1,step/2)
            or r1[0] != r0[1] or len(r1)!=5 or design['model']!='schnell' or design['train_base']!='custom'
            or design['search']['count']!=len(rows) or len(rows)!=128 or design['search']['sha256']!=digest(SEARCH)
            or design['search']['selected_rows_sha256']!=row_hash(rows) or step!=1/16):
        raise ValueError('Source gain search differs')
    holdout = [tuple(s['gains']) for s in r1[1:]]
    i, j = second['incumbent']
    if holdout != [(i-step/2,j),(i+step/2,j),(i,j-step/2),(i,j+step/2)] or set(holdout)&set(POINTS):
        raise ValueError('Incorrect set of held-out gains')
    policy = design['feature_policy']
    ref_hash = r0[0]['ref_features_sha256']
    real, meta = read_feature(RUN/'search/real.npz',rows,ref_hash,dict(policy,source='real MJHQ'))
    if (meta['image_hashes']!=design['search']['reference_image_sha256']
            or meta['image_hashes']!=[digest(Path(r['reference_image'])) for r in rows]):
        raise ValueError('Reference image bytes differ')
    common = dict(model='flux', execution_kind='native', execution_system='nunchaku_fused_flux_v2',
                  denoising_steps=4, resolution=1024, generation_batch_size=1,
                  guidance=0., max_sequence_length=256, control='custom', design_sha256=digest(RUN/'design.json'),
                  sample_count=len(rows), encoder_provenance=design['source']['official']['encoder_provenance'])
    features, sources, observed = {}, {}, {}
    for score in [*r0, *r1[1:]]:
        point = tuple(score['gains'])
        directory = RUN/'custom/search'/label(point)
        if (read(directory/'config.json')!=dict(common,gains=list(point)) or read(directory/'manifest.json')!=rows
                or read(directory/'fid.json')!=score or score['ref_features_sha256']!=ref_hash):
            raise ValueError(f'Invalid native config or score for {point}')
        matrix, info = read_feature(directory/'features.npz',rows,score['features_sha256'],
                                   dict(policy,config_sha256=digest(directory/'config.json')))
        if info['image_hashes']!=[digest(directory/'images'/(r['filename']+'.png')) for r in rows]:
            raise ValueError(f'Image bytes changed for {point}')
        features[point] = matrix.astype(np.float64)
        terms = fid_terms(matrix, real)
        if any(abs(terms[k]-score[k])>1e-7 for k in terms):
            raise ValueError(f'Failed to reproduce original FID for {point}')
        observed[point] = terms
        sources[label(point)] = dict(features=score['features_sha256'], config=info['config_sha256'],
                                     images_in_manifest_order=row_hash(info['image_hashes']))
    return features, real, observed, holdout, dict(generated=sources, reference=ref_hash,
        manifest=digest(SEARCH), ordered_rows=row_hash(rows), design=digest(RUN/'design.json'),
        rounds=[digest(RUN/f'rounds/{i}.json') for i in (0,1)])


def displacement(pred, actual, zero):
    truth, step, error = actual-zero, pred-zero, pred-actual
    true_norm = np.linalg.norm(truth,axis=1)
    step_norm = np.linalg.norm(step,axis=1)
    error_norm = np.linalg.norm(error,axis=1)
    dot = np.sum(truth*step,axis=1)
    valid = (step_norm>0)&(true_norm>0)
    cosine = dot[valid]/(step_norm[valid]*true_norm[valid])
    if not len(cosine):
        raise ValueError('No defined prompt displacement cosines')
    se = float(error_norm@error_norm)
    null_se = float(true_norm@true_norm)
    return dict(feature_squared_error=se, zero_move_squared_error=null_se, relative_rmse=(se/null_se)**.5,
                cosine_global=float(dot.sum()/np.sqrt((true_norm@true_norm)*(step_norm@step_norm))),
                prompt_cosine_median=float(np.median(cosine)), prompt_cosine_q25_q75=np.quantile(cosine,[.25,.75]).tolist(),
                defined_cosines=int(valid.sum()), fraction_prompt_error_below_null=float((error_norm<true_norm).mean()))


def fid_errors(predicted, measured):
    mean = predicted['mean_squared_distance']-measured['mean_squared_distance']
    trace = predicted['generated_trace']-measured['generated_trace']
    cross = -2*(predicted['cross_root_trace']-measured['cross_root_trace'])
    error = predicted['fid']-measured['fid']
    if not np.isclose(mean+trace+cross,error,rtol=0,atol=1e-8):
        raise ArithmeticError('Mean/covariance error does not sum to FID error')
    return dict(mean=mean, generated_trace=trace, minus_twice_cross_root=cross, error=error)


def main():
    features, real, measured, holdout, sources = read_inputs()
    base = features[BASE]
    center_fid = measured[BASE]['fid']
    step = 1/16
    grad_a = (features[1+step,1]-features[1-step,1])/(2*step)
    grad_f = (features[1,1+step]-features[1,1-step])/(2*step)
    records = []
    for a, f in holdout:
        prediction = base + (a-1)*grad_a + (f-1)*grad_f
        physical = features[a,f]
        terms = fid_terms(prediction, real)
        records.append(dict(gains=[a,f], offsets_in_first_round_units=[(a-1)/step,(f-1)/step],
            actual=measured[a,f], predicted=terms, displacement=displacement(prediction,physical,base),
            measured_delta_vs_unit=measured[a,f]['fid']-center_fid, predicted_delta_vs_unit=terms['fid']-center_fid,
            fid_error_terms=fid_errors(terms,measured[a,f])))
    # A distinct, convex interpolation is possible at exactly one unseen axial point.
    endpoint = (1-step,1.)
    midpoint = (1-step/2,1.)
    blend = (base+features[endpoint])/2
    blend_terms = fid_terms(blend,real)
    avg_trace = (measured[BASE]['generated_trace']+measured[endpoint]['generated_trace'])/2
    penalty = np.var(base-features[endpoint],axis=0,ddof=1).sum()/4
    if not np.isclose(avg_trace-penalty,blend_terms['generated_trace'],rtol=0,atol=1e-8):
        raise ArithmeticError('Paired midpoint covariance identity failed')
    midpoint_analysis = dict(gains=list(midpoint), endpoint_gains=[list(BASE),list(endpoint)],
        average_endpoint_cov_trace=avg_trace, one_quarter_cov_trace_difference=float(penalty),
        average_endpoint_fid=(measured[BASE]['fid']+measured[endpoint]['fid'])/2,
        blended_features=blend_terms, actual=measured[midpoint], predicted_minus_actual=fid_errors(blend_terms,measured[midpoint]),
        displacement=displacement(blend,features[midpoint],base))
    actual = np.array([r['actual']['fid'] for r in records])
    pred = np.array([r['predicted']['fid'] for r in records])
    se = sum(r['displacement']['feature_squared_error'] for r in records)
    null_se = sum(r['displacement']['zero_move_squared_error'] for r in records)
    incumbent_fid = measured[endpoint]['fid']
    aggregate = dict(baseline_fid=center_fid, round1_winner_fid=incumbent_fid, pooled_relative_rmse=(se/null_se)**.5,
        pooled_feature_mse_skill_vs_zero_move=1-se/null_se, heldout_central_difference_fid_mae=float(abs(pred-actual).mean()),
        heldout_zero_move_fid_mae=float(abs(center_fid-actual).mean()), heldout_fid_spearman=float(spearmanr(actual,pred).statistic),
        heldout_direction_correct_vs_unit=int(np.sum((actual-center_fid)*(pred-center_fid)>0)),
        heldout_actual_improvements_vs_unit=int(sum(actual<center_fid)), heldout_predicted_improvements_vs_unit=int(sum(pred<center_fid)),
        heldout_actual_improvements_vs_incumbent=int(sum(actual<incumbent_fid)),
        heldout_predicted_improvements_vs_incumbent=int(sum(pred<incumbent_fid)),
        best_measured_heldout=records[int(actual.argmin())]['gains'], best_predicted_heldout=records[int(pred.argmin())]['gains'])
    paths = [Path(__file__), ROOT/'scripts/search_fid_features.py', ROOT/'scripts/paired_fid_sensitivity.py',
             Path(__file__).with_name('compare_flux_supervisors.py')]
    report = dict(model='FLUX.1-schnell Nunchaku fused native NVFP4 SVD32, 4 steps, 1024px',
        method='For each of 128 fixed prompt/seed triples, predict F0+(a-1)(F_a+ - F_a-)/(2h)+(f-1)(F_f+ - F_f-)/(2h), h=1/16. Zero movement predicts F0 for every gain. Use unnormalized absolute 2048D Inception features.',
        scope='Retrospective holdout across gain settings only. The same 128 prompts and seeds occur at all nine settings. No new renders, withheld prompts, or independent seed repeats. The second-round center is the measured first-round FID winner.',
        fit=[dict(gains=list(p),observed=measured[p]) for p in POINTS], heldout=records, aggregate=aggregate,
        midpoint=midpoint_analysis, sources=sources, code={str(p.relative_to(ROOT)):digest(p) for p in paths})
    save(OUT/'response.json',report)
    print(aggregate, flush=True)


if __name__=='__main__':
    main()
