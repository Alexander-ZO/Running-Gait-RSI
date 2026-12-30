"""事后机制检查：仅重置第 50 代步长，保留动作价值，不改变主实验结果。"""
from run_real import OUT, load, save, search, evaluate, Config, json, SEEDS


def main():
    refs, samples=load()
    checks=[]
    for seed in SEEDS:
        for r in refs:
            key,i=r['subject'],r['clip']
            source=json.loads((OUT/f'logs/subject_{key}_adaptive_{seed}.json').read_text())
            state=dict(values=source['history'][-1]['state']['values'],
                       steps=source['initial_state']['steps'])
            train=[samples[q['clip']] for q in refs if q['subject']==key and q['clip']!=i]
            run=search(train,20,100+seed,state=state)
            score,ms=evaluate([samples[i]],Config(**run['best']))
            checks.append(dict(subject=key,clip=i,seed=seed,generation='50_reset',
                               gain=run['score']-run['initial_score'],score=score,status=ms[0]['status']))
            (OUT/f'logs/reset_{i}_{seed}.json').write_text(json.dumps(run,allow_nan=False))
    save('posthoc.csv',checks)
    print(*(sum(r[k] for r in checks)/len(checks) for k in ['gain','score']))


if __name__=='__main__':
    main()
