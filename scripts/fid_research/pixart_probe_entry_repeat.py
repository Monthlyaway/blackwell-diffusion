"""Check whether the pilot and FID40 runners repeat the same 1024 PNG at matching native gain settings."""
from pathlib import Path
from pixart_gain_finite_difference import OUT as FD, PROBES, probes
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest, record
from pixart_trajectory_panel import OUT


def main():
    first=read(OUT/'fit.json')[0]
    stem=first['filename']
    pilot=read(OUT/'pilot/completion.json')
    endpoints=pilot['physical_finite_difference']
    pairs=probes([.5,.5])
    if endpoints['gains']!=[pairs[a] for a in PROBES] or endpoints['radius']!=.125:
        raise ValueError('Mismatched physical probes')
    rows=[read(folder/'rows'/(stem+'.json')) for folder in (OUT/'pilot',OUT/'fit',FD/'fit')]
    if any((r['id'],r['seed'])!=(first['id'],first['seed']) for r in rows):
        raise ValueError('Mismatched prompt or seed')
    def compare(a,b,sa,sb):
        x,y=digest(a),digest(b)
        if (x,y)!=(sa,sb):
            raise ValueError('Archived PNG changed')
        return dict(pilot_sha256=x,measured_sha256=y,identical=x==y)
    checked={'center':compare(OUT/'pilot/images'/(stem+'.png'),OUT/'fit/images'/(stem+'.png'),rows[0]['png'],rows[1]['png'])}
    for i,arm in enumerate(PROBES):
        png=OUT/'pilot/finite_difference'/f'axis{i//2}_sign{(-1,1)[i%2]:+d}.png'
        checked[arm]=compare(png,FD/'fit/images'/arm/(stem+'.png'),endpoints['images'][i],rows[2]['images'][arm])
    record(FD/'fit/pilot_entry_repeat.json',dict(source=digest(Path(__file__)),prompt=first['id'],seed=first['seed'],
           pilot=digest(OUT/'pilot/completion.json'),fit=digest(FD/'fit/completion.json'),
           checked=checked,n_prompts=1,identical_pngs=sum(v['identical'] for v in checked.values())),immutable=True)


if __name__=='__main__':
    main()
