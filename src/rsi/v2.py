"""V2 探索性策略。与 V1 共用候选操作和原始关键点，不改变 V1 实现。"""
from dataclasses import asdict
import numpy as np
from scipy.signal import lombscargle
from .quality import quality
from .loop import ACTIONS, LIMITS, propose
from .evaluator import Config,evaluate


def periodic(track,fps,threshold=.2):
    """仅在单侧持续有效且两半段频率一致时，用可见侧主频估算整段总步数。"""
    rates,_=quality(track)
    if min(rates)>=.5 or max(rates)<.8:
        return None
    y=track[0][np.argmax(rates)]
    if len(y)<8*fps:
        return None
    # 每个同侧周期约包含两次交替接触；不重建缺失的触地时刻。
    grid=np.linspace(.6,2.,281)
    def peak(part):
        mask=np.isfinite(part)
        if mask.mean()<.7 or np.std(part[mask])<1e-6:
            return None
        signal=part[mask]-part[mask].mean()
        power=lombscargle(np.flatnonzero(mask)/fps,signal,2*np.pi*grid,normalize=True)
        return float(grid[np.argmax(power)]) if power.max()>=threshold else None
    freq=[peak(part) for part in [y,*np.array_split(y,2)]]
    if None in freq or max(freq)-min(freq)>.10:
        return None
    return dict(count=round(2*freq[0]*len(y)/fps),hz=freq)


def assess(samples,cfg,route):
    _,details=evaluate(samples,cfg)
    for d in details:
        if d['clip'] in route:
            d.update(route[d['clip']])
            d['error']=d['count']-d['reference']
            d['loss']=min(1.,abs(d['error'])/d['reference'])
            d['status']='single_period'
    return 1-sum(d['loss'] for d in details)/len(details),details


def optimize(dev,seed,route,restart=True,regularize=True,state=None,budget=50):
    """继承动作价值，连续十次无提升时重启步长，保留已接受的检测器。"""
    rng=np.random.default_rng(seed)
    initial=dict(window=.05,interval=.15,prominence=.08)
    steps=initial.copy() if state is None or restart else state['steps'].copy()
    q=np.zeros(len(ACTIONS)) if state is None else np.array(state['values'],dtype=float)
    cfg=Config()
    score,details=assess(dev,cfg,route)
    log=dict(initial=score,history=[],seed=seed,restart=restart,regularize=regularize)
    stale=parent=0
    for iteration in range(1,budget+1):
        weights=np.exp((q-q.max())/.12)
        exploration=.5 if regularize else .15
        prob=(1-exploration)*weights/weights.sum()+exploration/len(q)
        j=int(rng.choice(len(q),p=prob))
        action=ACTIONS[j]
        usable=[d for d in details if d['status'] not in ('insufficient','single_period')]
        worst=max(usable or details,key=lambda x:x['loss'])
        diagnosis='over' if (worst['error'] or 0)>0 else 'under'
        if worst['status']=='asymmetric' and action=='feature' and cfg.feature!='single':
            from dataclasses import replace
            candidate=replace(cfg,feature='single')
        else:
            candidate=propose(cfg,action,steps.get(action),diagnosis,rng)
        new,metrics=assess(dev,candidate,route)
        reward=new-score
        q[j]+=.35*(reward-q[j])
        if action in steps:
            steps[action]=min(LIMITS[action][1]/2,max(.015,steps[action]*(1.15 if reward>0 else .8)))
        stale=0 if reward>0 else stale+1
        reset=restart and stale>=10
        if reset:
            steps=initial.copy()
            stale=0
        log['history'].append(dict(iteration=iteration,parent=parent,action=action,actions=ACTIONS,
            probability=prob.tolist(),before=asdict(cfg),candidate=asdict(candidate),score=new,
            metrics=metrics,reward=reward,accepted=reward>0,reset=reset,
            state=dict(values=q.tolist(),steps=steps.copy())))
        if reward>0:
            cfg,score,details,parent=candidate,new,metrics,iteration
    log.update(best=asdict(cfg),score=score,version=parent)
    return log

