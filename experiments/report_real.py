"""汇总真实实验。每个种子先汇总全部留出片段，再计算种子间波动。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_real import OUT,read,save,json,MODES,load,Config,evaluate,DATA

names=['原始基线','随机搜索','固定策略','自适应','固定概率','固定步长']
methods=['baseline',*MODES]
colors=['#667588','#186299','#986b31','#008477','#6a559e','#9d4958']


def summarize():
    rows=read(OUT/'details.csv')
    runs=read(OUT/'runs.csv')
    refs,samples=load()
    assert len(rows)==312 and len(runs)==130
    summary=[]
    curves={m:[] for m in methods}
    for r in runs:
        g,k,m,s=(r[t] for t in ['group','held_out','method','seed'])
        log=json.loads((OUT/f'logs/{g}_{k}_{m}_{s}.json').read_text())
        assert set(log['dev']).isdisjoint(log['test'])
        assert set(log['test'])=={a['clip'] for a in refs if a[g]==k}
        assert len(log['history'])==(0 if m=='baseline' else 50)
        score=log.get('initial_score',log['score'])
        path=[score]
        for h in log['history']:
            assert h['previous_score']==score
            assert h['accepted']==(h['candidate_score']>score)
            score=max(score,h['candidate_score'])
            path.append(score)
        assert score==log['score']
        assert evaluate([samples[i] for i in log['test']],Config(**log['best']))[0]==float(r['test'])
        if g=='subject':
            curves[m].append(path if len(path)>1 else path*51)
    for g in ['subject','view']:
        for m in methods:
            group=[x for x in rows if x['method']==m and x['group']==g]
            per_seed=[]
            for seed in set(x['seed'] for x in group):
                part=[x for x in group if x['seed']==seed]
                assert len(part)==6 and {x['clip'] for x in part if x['count']==''}=={'2'}
                per_seed.append(np.mean([float(x['loss']) for x in part]))
            def mean(k):
                return np.mean([float(x[k]) for x in group if x[k]])
            summary.append(dict(split=g,method=m,available='5 of 6',loss_pct=100*mean('loss'),
                       sd_pct=100*np.std(per_seed),mae=mean('ae'),cadence_mae=mean('cadence_ae'),
                       alt_loss_pct=100*mean('alt_loss')))
    save('summary.csv',summary)
    return summary,runs,curves


def draw():
    summary,runs,curves=summarize()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.spines.top':False,
                         'axes.spines.right':False,'font.size':10,'axes.unicode_minus':False})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    a,b,c,d=axs.flat
    pos=np.arange(6)
    for j,(g,label,color) in enumerate([('subject','跨人','#23678b'),('view','跨视角','#e69344')]):
        data=[x for x in summary if x['split']==g]
        bar=a.bar(pos+(j-.5)*.39,[x['loss_pct'] for x in data],.39,color=color,label=label)
        a.bar_label(bar,fmt='%.1f',fontsize=8,padding=2)
    a.set(xticks=pos,xticklabels=names,ylabel='含失败惩罚的平均损失（%）',ylim=(0,71))
    a.legend(ncol=2,frameon=False)
    for j,p in enumerate(['A','B']):
        vals=[np.mean([100*(1-float(x['test'])) for x in runs if x['held_out']==p and x['method']==m]) for m in methods]
        b.bar(pos+(j-.5)*.39,vals,.39,label='留出 '+p,color=['#23678b','#e69344'][j])
    b.set(xticks=pos,xticklabels=names,ylabel='测试损失（%）',ylim=(0,100))
    b.legend(ncol=2,frameon=False)
    for i,m in enumerate(methods[:4]):
        c.plot(np.mean(curves[m],axis=0),color=colors[i],label=names[i],lw=2)
    c.set(xlabel='候选评价次数',ylabel='开发集历史最佳得分',ylim=(.35,.85))
    c.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,.16))
    data=read(OUT/'transfer.csv')
    assert len(data)==180
    gen=list(range(0,51,10))
    for k,label,color in [('gain','两段校准集得分增益','#bc6226'),('score','第三段测试得分','#186299')]:
        d.plot(gen,[np.mean([float(x[k]) for x in data if int(x['generation'])==t]) for t in gen],
               marker='o',color=color,label=label)
    d.set(xlabel='迁移的优化器代数',ylabel='得分或增益',ylim=(0,.65))
    d.legend(frameon=False,ncol=2,fontsize=9)
    for ax,title in zip(axs.flat,['A   两种留出方式的测试损失（越低越好）','B   分跑者结果（越低越好）',
                                  'C   跨人实验的开发集收敛过程','D   重启后搜索 20 次的跨代复测']):
        ax.set_title(title,loc='left',pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.19)
    fig.savefig(OUT/'overview.png',dpi=200)
    fig.savefig(OUT/'overview.svg')
    from PIL import Image
    im=Image.open(OUT/'overview.png')
    im.thumbnail((850,600))
    im.save(OUT/'preview.png')


if __name__=='__main__':
    draw()



