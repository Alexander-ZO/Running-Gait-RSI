"""无需安装依赖，复核已归档的决策链及留出统计。"""
import csv
from pathlib import Path
from statistics import mean, pstdev
from math import isclose

def read(name):
    with (Path(__file__).resolve().parents[1]/'evidence'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def verify():
    if not __debug__:
        raise RuntimeError("请关闭 -O 优化后运行")
    rows = read('iterations.csv')
    assert len(rows)==1250
    for run in range(1,26):
        block=[r for r in rows if int(r['run'])==run]
        assert len(block)==50
        parent, best=0,float(block[0]['previous'])
        for t,r in enumerate(block,1):
            assert int(r['iteration'])==t and int(r['parent'])==parent
            assert float(r['previous'])==best
            value=float(r['score'])
            assert isclose(value-best,float(r['reward']),abs_tol=1e-12)
            assert r['accepted']==str(value>best)
            if value>best:
                parent,best=t,value
    print('accepted, tied, worse:',sum(float(r['reward'])>0 for r in rows),sum(float(r['reward'])==0 for r in rows),sum(float(r['reward'])<0 for r in rows))
    losses=read('losses.csv')
    summary=read('v3.csv')
    assert len(summary)==18 and len(losses)==1080
    for row in summary:
        for post,key in enumerate(('raw','post')):
            scores=[]
            for seed in range(5):
                part=[r for r in losses if r['group']==row['group'] and r['method']==row['method'] and int(r['post'])==post and int(r['seed'])==seed]
                assert sorted(r['clip'] for r in part)==list('123456')
                scores.append(100*mean(float(r['loss']) for r in part))
            assert isclose(mean(scores),float(row[key]),abs_tol=1e-8)
            assert isclose(pstdev(scores),float(row[key+'_sd']),abs_tol=1e-8)
    pairs={(r['clip'],r['seed'],int(r['generation'])):float(r['loss']) for r in read('transfer.csv')}
    assert len(pairs)==60
    diff=[pairs[i,s,50]-pairs[i,s,0] for i in '123456' for s in '01234']
    print('transfer better, tied, worse:',sum(x<0 for x in diff),diff.count(0),sum(x>0 for x in diff))
    print('Verified 1250 decisions and 18 summary rows.')

if __name__=='__main__':
    verify()
