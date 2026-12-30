"""对照组从原日志读取冻结配置。所有组在相同测试轨迹上重算。"""
from run_real import ROOT,load,folds,Config,SEEDS,csv,json
from src.rsi.v3 import search_v3
from src.rsi.v2 import assess,periodic

OUT=ROOT/'results/real_v3'
MODES={'v3':{},'no_context':dict(context=False),'static':dict(dynamic=False),
       'plain':dict(robust=False),'no_memory':dict(learn=False)}


def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    refs,samples=load()
    logs=OUT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    route={i:p for i,tr,f,_ in samples.values() if (p:=periodic(tr,f,.1))}
    results,replay=[],[]
    for g,k,dev,test in folds(refs):
        for seed in SEEDS:
            for mode in ['random','fixed','adaptive','optimizer',*MODES]:
                file=f'{g}_{k}_{mode}_{seed}.json'
                if mode in MODES:
                    run=search_v3([samples[i] for i in dev],seed,**MODES[mode])
                    run.update(dev=dev,test=test)
                    (logs/file).write_text(json.dumps(run,allow_nan=False))
                else:
                    folder='real_v2' if mode=='optimizer' else 'real_v1'
                    run=json.loads((OUT.parent/folder/'logs'/file).read_text())
                assert run['dev']==dev and run['test']==test and len(run['history'])==50
                for post in (0,1):
                    _,rows=assess([samples[i] for i in test],Config(**run['best']),route if post else {})
                    for r in rows:
                        r.pop('hz',None)
                        results.append(dict(group=g,key=k,seed=seed,method=mode,post=post,**r))
        print(g,k,flush=True)
    save('predictions.csv',results)
    # 迁移诊断单列，目标跑者两段用于再学习，第三段只评价。
    for r in refs:
        k,i=r['subject'],r['clip']
        dev=[s['clip'] for s in refs if s['subject']==k and s['clip']!=i]
        for seed in SEEDS:
            state=json.loads((logs/f'subject_{k}_v3_{seed}.json').read_text())['state']
            for gen,init in [(0,None),(50,state)]:
                run=search_v3([samples[j] for j in dev],100+seed,20,state=init)
                run.update(dev=dev,test=[i],source_generation=gen)
                (logs/f'replay_{i}_{seed}_{gen}.json').write_text(json.dumps(run,allow_nan=False))
                score,_=assess([samples[i]],Config(**run['best']),{})
                replay.append(dict(subject=k,clip=i,seed=seed,generation=gen,loss=1-score))
    save('transfer.csv',replay)


if __name__=='__main__': main()
