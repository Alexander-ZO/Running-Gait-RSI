"""同一批样本的事后探索。重新生成 V1 控制并核对已有记录。"""
from run_real import load, folds, read, OUT as V1, SEEDS, json, csv, Config
from src.rsi.v2 import periodic, optimize, assess

OUT=V1.parent/'real_v2'
modes={'control':(False,False,False),'restart':(False,True,False),
       'explore':(False,False,True),'optimizer':(False,True,True),
       'route':(True,False,False),'combined':(True,True,True)}


def save(file,rows):
    with (OUT/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    refs,samples=load()
    logs=OUT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    routes={}
    for threshold in (.2,.1):
        routes[threshold]={}
        for i,t,f,_ in samples.values():
            signal=periodic(t,f,threshold)
            if signal:
                routes[threshold][i]=signal
    print(routes,flush=True)
    (OUT/'routes.json').write_text(json.dumps(routes,indent=2))
    print('严格门槛触发数', len(routes[.2]))
    results=[]
    for g,k,dev,test in folds(refs):
        for mode,(use_route,reset,reg) in modes.items():
            route=routes[.1] if use_route else {}
            for seed in SEEDS:
                log=optimize([samples[i] for i in dev],seed,{i:route[i] for i in dev if i in route},reset,reg)
                if mode=='control':
                    old=json.loads((V1/f'logs/{g}_{k}_adaptive_{seed}.json').read_text())
                    assert log['best']==old['best'] and log['score']==old['score']
                score,metrics=assess([samples[i] for i in test],Config(**log['best']),route)
                log.update(dev=dev,test=test,method=mode,route_enabled=use_route)
                (logs/f'{g}_{k}_{mode}_{seed}.json').write_text(json.dumps(log,allow_nan=False))
                for m in metrics:
                    results.append(dict(group=g,held_out=k,mode=mode,seed=seed,dev_score=log['score'],
                            resets=sum(h['reset'] for h in log['history']),**dict(m,hz=m.get('hz',None))))
        print(g,k,flush=True)
    save('predictions.csv',results)
    # 迁移时保持 V1 的动作价值与目标任务输入相同，分离跨任务重置和任务内重启。
    rows=[]
    for row in refs:
        k,i=row['subject'],row['clip']
        dev=[x['clip'] for x in refs if x['subject']==k and x['clip']!=i]
        for seed in SEEDS:
            source=json.loads((V1/f'logs/subject_{k}_adaptive_{seed}.json').read_text())
            state=source['history'][-1]['state']
            log=optimize([samples[j] for j in dev],100+seed,{},True,True,state,20)
            score,_=assess([samples[i]],Config(**log['best']),{})
            rows.append(dict(clip=i,seed=seed,gain=log['score']-log['initial'],score=score))
            (logs/f'replay_{i}_{seed}.json').write_text(json.dumps(log,allow_nan=False))
    save('transfer.csv',rows)


if __name__=='__main__':
    main()
