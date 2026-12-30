"""V3 在固定动作空间内用线性置信上界选择修改项。只接收开发样本。"""
from dataclasses import asdict
import numpy as np
from .evaluator import Config,evaluate
from .loop import ACTIONS,propose


def utility(rows,robust):
    # 全部视频等权。增加低覆盖和片段间误差不均的代价，无额外候选评估。
    losses=[d['loss'] for d in rows]
    penalty=.05*(1-np.mean([d['coverage'] for d in rows]))+.05*np.std(losses)
    return float(1-np.mean(losses)-(penalty if robust else 0))


def search_v3(dev,seed,budget=50,state=None,context=True,dynamic=True,robust=True,learn=True):
    rng=np.random.default_rng(seed)
    # 每项操作独立保存岭回归统计量。跨任务只复制统计量，不复制最终参数。
    A=np.stack([np.eye(5) for _ in ACTIONS]) if state is None else np.array(state['A'],float)
    b=np.zeros((len(ACTIONS),5)) if state is None else np.array(state['b'],float)
    cfg=Config()
    _,rows=evaluate(dev,cfg)
    score=utility(rows,robust)
    log=dict(seed=seed,initial=score,actions=ACTIONS,context=context,dynamic=dynamic,
             robust=robust,learn=learn,history=[])
    parent=stale=0
    for t in range(1,budget+1):
        valid=[d for d in rows if d['status']!='insufficient']
        worst=max(valid or rows,key=lambda d:d['loss'])
        err=worst['error'] or 0
        x=np.array([1,np.sign(err),worst['loss'],1-worst['coverage'],
                    float(worst['status']=='asymmetric')],float)
        if not context:
            x[1:]=0
        # 停滞时提高不确定性奖励，同时扩大连续参数的试探范围。
        factor=1+min(stale,10)/10 if dynamic else 1.
        z=np.linalg.solve(A,np.broadcast_to(x,(len(ACTIONS),5))[...,None])[...,0]
        ucb=(z*b).sum(axis=1)+.12*factor*np.sqrt(z@x)
        j=int(rng.choice(np.flatnonzero(np.isclose(ucb,ucb.max()))))
        action=ACTIONS[j]
        step={'window':.05,'interval':.15,'prominence':.08}.get(action,0)*factor
        trial=propose(cfg,action,step,'over' if err>0 else 'under',rng)
        _,metrics=evaluate(dev,trial)
        new=utility(metrics,robust)
        reward=new-score
        # 被拒绝的修改也留下证据。只有严格改善才替换当前检测器。
        if learn:
            A[j]+=np.outer(x,x)
            b[j]+=reward*x
        log['history'].append(dict(iteration=t,parent=parent,context=x.tolist(),ucb=ucb.tolist(),
            action=action,factor=factor,before=asdict(cfg),candidate=asdict(trial),
            previous=score,score=new,metrics=metrics,reward=reward,accepted=reward>0))
        stale+=1
        if reward>0:
            cfg,rows,score,parent,stale=trial,metrics,new,t,0
    log.update(best=asdict(cfg),score=score,state=dict(A=A.tolist(),b=b.tolist()),version=parent)
    return log
