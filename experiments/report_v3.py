"""从留出明细重建图表。标准差描述搜索种子波动。"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_v3 import OUT,save,SEEDS
from run_real import read,load,Config,evaluate
from src.rsi.quality import runs

names=dict(random='随机',fixed='固定',adaptive='V1',optimizer='V2',v3='V3',
           no_context='去上下文',static='固定探索',plain='仅计数',no_memory='去记忆')


def main():
    rows=read(OUT/'predictions.csv')
    summary=[]
    for group in ['subject','view']:
        for method in names:
            block=[r for r in rows if r['method']==method and r['group']==group]
            row=dict(group=group,method=method)
            for p,label in [('0','raw'),('1','post')]:
                scores=[]
                for s in SEEDS:
                    test=[r for r in block if r['seed']==str(s) and r['post']==p]
                    assert sorted(r['clip'] for r in test)==list('123456')
                    scores.append(np.mean([float(r['loss']) for r in test])*100)
                row[label]=np.mean(scores)
                row[label+'_sd']=np.std(scores)
            summary.append(row)
            print(group,method,*[round(v,2) for v in list(row.values())[2:]])
    save('summary.csv',summary)
    transfer=read(OUT/'transfer.csv')
    loss=np.array([float(r['loss']) for r in transfer]).reshape(-1,2)
    diff=loss[:,1]-loss[:,0]
    print('transfer',loss.mean(axis=0),sum(diff<0),sum(diff==0),sum(diff>0))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True,layout='constrained')
    for ax,g,title in zip(axs,['subject','view'],['跨跑者','跨视角']):
        part=[r for r in summary if r['group']==g]
        y=np.arange(len(part))
        for key,offset,c,label in [('raw',-.18,'#225478','原始计数'),('post',.18,'#119783','统一频谱后处理')]:
            ax.barh(y+offset,[r[key] for r in part],.34,color=c,label=label,
                    xerr=[r[key+'_sd'] for r in part],ecolor='#333333',capsize=2)
        ax.set_yticks(y,list(names.values()))
        ax.set(xlabel='平均损失（%，越低越好）',title=title)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.2)
    axs[0].invert_yaxis()
    axs[1].legend(loc='lower right',fontsize=8,bbox_to_anchor=(1,1.03),ncol=2)
    fig.savefig(OUT/'comparison.png',dpi=180)


    # 预先固定第一折、首个种子，不挑选效果最好的轨迹。
    source=sorted((OUT/'logs').glob('subject_*_v3_0.json'))[0]
    log=json.loads(source.read_text())
    steps=log['history']
    x=np.arange(1,len(steps)+1)
    cand=np.array([h['score'] for h in steps])
    accept=np.array([h['accepted'] for h in steps])
    kept=np.maximum.accumulate(np.r_[log['initial'],cand])
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    ax.step(np.arange(len(kept)),kept,where='post',label='保留版本',color='#225478')
    ax.scatter(x[~accept],cand[~accept],marker='x',color='#aa5038',label='拒绝')
    ax.scatter(x[accept],cand[accept],color='#119783',label='接受',zorder=3)
    ax.set(xlabel='候选评估轮次',ylabel='开发集综合得分（越高越好）',
           title='V3 搜索轨迹  ·  跨人首折，种子 0')
    ax.legend(ncol=3,loc='lower right')
    fig.savefig(OUT/'trace.png',dpi=180)


if __name__=='__main__': main()
