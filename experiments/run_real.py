"""双向跨人主实验、跨视角对照与独立的跨代程序复测。只在开发子集调用 search。"""
from pathlib import Path
import sys, csv, json, time, hashlib
from dataclasses import asdict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rsi.quality import extract
from src.rsi.evaluator import Config,evaluate
from src.rsi.loop import search

DATA=ROOT/'data'
OUT=ROOT/'results/real_v1'
MODES=dict(random=dict(random_search=True), fixed=dict(adaptive=False),
           adaptive={}, no_prob=dict(learn_prob=False), no_step=dict(learn_step=False))
SEEDS=range(5)


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(name,records):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def load():
    refs=read(DATA/'annotations/count_reference.csv')
    meta={r['number']:r for r in read(DATA/'treadmill_quality.csv')}
    samples={}
    for r in refs:
        i=r['clip']
        m=meta[i]
        assert r['subject']==m['subject'] and r['view']==m['view']
        assert r['round1']==r['round2']==r['reference_count']
        rows=read(DATA/'processed'/(m['video']+'.csv'))
        assert [int(z['frame_index']) for z in rows]==list(range(int(m['decoded'])))
        samples[i]=(i,extract(rows),float(m['fps']),int(r['reference_count']))
    assert len(samples)==len(refs)==6
    return refs,samples


def folds(refs):
    for group in ('subject','view'):
        for key in sorted({r[group] for r in refs}):
            dev=[r['clip'] for r in refs if r[group]!=key]
            test=[r['clip'] for r in refs if r[group]==key]
            assert not set(dev)&set(test) and len(dev)+len(test)==6
            yield group,key,dev,test


def main():
    logs=OUT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    refs,samples=load()
    data={r['clip']:r for r in refs}
    inputs=[DATA/'annotations/count_reference.csv',DATA/'treadmill_quality.csv']+[
        DATA/'processed'/(m['video']+'.csv') for m in read(DATA/'treadmill_quality.csv')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (OUT/'inputs.json').write_text(json.dumps(hashes,indent=2))
    details,summary,replay=[],[],[]
    for group,key,dev,test in folds(refs):
        train=[samples[i] for i in dev]
        for mode in ['baseline',*MODES]:
            for seed in ([0] if mode=='baseline' else SEEDS):
                start=time.perf_counter()
                if mode=='baseline':
                    run=dict(best=asdict(Config()),score=evaluate(train,Config())[0],history=[],version=0)
                else:
                    run=search(train,50,seed,**MODES[mode])
                elapsed=time.perf_counter()-start
                # 此前已确定最终版本，测试得分不参与选择。
                cfg=Config(**run['best'])
                score,metrics=evaluate([samples[i] for i in test],cfg)
                ids=dict(group=group,held_out=key,method=mode,seed=seed)
                run.update(dev=dev,test=test,**ids)
                (logs/f'{group}_{key}_{mode}_{seed}.json').write_text(json.dumps(run,allow_nan=False))
                summary.append(dict(**ids,development=run['score'],test=score,version=run['version'],
                    accepted=sum(h['accepted'] for h in run['history']),search_seconds=elapsed))
                for m in metrics:
                    info=data[m['clip']]
                    count=m['count']
                    err=None if count is None else abs(m['error'])
                    alt=int(info['exclude_first_sensitivity'])
                    details.append(dict(**ids,**m,ae=err,
                        cadence_ae=None if err is None else err*60/float(info['duration_s']),
                        alt_loss=1 if count is None else min(1,abs(count-alt)/alt)))
        print(group,key,flush=True)
    save('details.csv',details)
    save('runs.csv',summary)
    # 独立的元优化诊断。用另一名跑者的两段重新搜索，第三段只打分。
    # 不将这组结果当作跨人泛化主实验。
    for group,key,dev,test in folds(refs):
        if group!='subject':continue
        for seed in SEEDS:
            src=json.loads((logs/f'subject_{key}_adaptive_{seed}.json').read_text())
            states=[src['initial_state']]+[h['state'] for h in src['history'][9::10]]
            for i in test:
                sub=[samples[j] for j in test if j!=i]
                for k,state in enumerate(states):
                    r=search(sub,20,100+seed,state=state)
                    score,ms=evaluate([samples[i]],Config(**r['best']))
                    replay.append(dict(subject=key,clip=i,seed=seed,generation=k*10,
                        gain=r['score']-r['initial_score'],score=score,status=ms[0]['status']))
                    (logs/f'replay_{i}_{seed}_{k*10}.json').write_text(json.dumps(r,allow_nan=False))
    save('transfer.csv',replay)


if __name__=='__main__':
    main()
