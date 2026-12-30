"""受限的策略更新实验。外层动作集合和学习规则固定。"""
from dataclasses import asdict,replace
import numpy as np
from .evaluator import Config,evaluate

OPTIONS = dict(feature=('ankle','relative','difference','single'),smooth=(1,3,5),
               gap=(0,1,2),filter_type=('median','mean'))
ACTIONS = ('feature','smooth','window','interval','prominence','gap','filter_type')
LIMITS = {'window':(.05,.32),'interval':(0.,.65),'prominence':(0.,.55)}


def propose(cfg,action,step,diagnosis,rng):
    old = getattr(cfg,action)
    if action in OPTIONS:
        choices = [v for v in OPTIONS[action] if v!=old]
        new = choices[int(rng.integers(len(choices)))]
    else:
        lo,hi = LIMITS[action]
        sign = 1 if diagnosis=='over' else -1
        if rng.random()<.25:
            sign *= -1
        new = min(hi,max(lo,old+sign*step))
        if new==old:
            new = min(hi,max(lo,old-sign*step))
    if action=='filter_type' and cfg.smooth==1:
        return replace(cfg,filter_type=new,smooth=3)
    return replace(cfg,**{action:new})


def search(samples,budget=50,seed=42,adaptive=True,state=None,random_search=False,learn_prob=True,learn_step=True):
    """从同一基线出发。传入历史策略状态可用于后续跨代复测。"""
    if random_search:
        adaptive=False
    rng = np.random.default_rng(seed)
    values = np.zeros(len(ACTIONS)) if state is None else np.array(state['values'],dtype=float)
    steps = dict(window=.05,interval=.15,prominence=.08) if state is None else state['steps'].copy()
    cfg = Config()
    score,detail = evaluate(samples,cfg)
    def snapshot():
        return dict(values=values.tolist(),steps=steps.copy())
    result = dict(seed=seed,random_search=random_search,adaptive=adaptive,initial_score=score,initial=detail,
                  initial_state=snapshot(),history=[])
    parent = 0
    for t in range(1,budget+1):
        # 保留 15% 均匀探索。固定策略对照组不更新价值或步长。
        weights = np.exp((values-values.max())/.12)
        prob = .85*weights/weights.sum()+.15/len(ACTIONS) if adaptive and learn_prob else np.ones(len(ACTIONS))/len(ACTIONS)
        index = int(rng.choice(len(ACTIONS),p=prob))
        action = ACTIONS[index]
        # 质量门槛以下的片段仍计入损失，但不让无法改变的缺失长期主导搜索方向。
        usable = [d for d in detail if d['status']!='insufficient']
        worst = max(usable or detail,key=lambda d:d['loss'])
        diagnosis = ('missing' if worst['error'] is None else
                     'over' if worst['error']>0 else 'under' if worst['error']<0 else 'matched')
        if random_search:
            # 独立抽取完整配置，不读取父版本决定下一候选；只保留最好结果。
            settings={k:v[int(rng.integers(len(v)))] for k,v in OPTIONS.items()}
            settings.update({k:float(rng.uniform(*v)) if rng.random()<.7 or k=='window' else 0.
                             for k,v in LIMITS.items()})
            action='independent'
            candidate=Config(**settings)
        elif worst['status']=='asymmetric' and action=='feature' and cfg.feature!='single':
            candidate = replace(cfg,feature='single')
        else:
            candidate = propose(cfg,action,steps.get(action),diagnosis,rng)
        new,metrics = evaluate(samples,candidate)
        reward = new-score
        if adaptive:
            values[index] += .35*(reward-values[index])
            if learn_step and action in steps:
                steps[action] = min(LIMITS[action][1]/2,max(.015,steps[action]*(1.15 if reward>0 else .8)))
        result['history'].append(dict(iteration=t,parent=parent,diagnosis=diagnosis,
            actions=ACTIONS,probability=None if random_search else prob.tolist(),action=action,before=asdict(cfg),
            candidate=asdict(candidate),previous_score=score,candidate_score=new,
            metrics=metrics,reward=reward,accepted=reward>0,state=snapshot()))
        if reward>0:
            cfg,score,detail,parent = candidate,new,metrics,t
    result.update(best=asdict(cfg),score=score,version=parent)
    return result
