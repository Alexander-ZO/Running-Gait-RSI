"""冻结搜索结果后的同规则对照。输出完整数据与图，不按测试成绩选择种子。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_v2 import OUT,V1,read,save,json,load,modes,assess,Config

labels={'baseline':'基线','random':'随机','fixed':'固定','no_prob':'固定概率','no_step':'固定步长',
        'control':'V1','restart':'重启','explore':'探索','optimizer':'重启＋探索','route':'仅单侧','combined':'联合'}


def main():
    refs,samples=load()
    duration={x['clip']:float(x['duration_s']) for x in refs}
    route=json.loads((OUT/'routes.json').read_text())['0.1']
    v1=read(V1/'details.csv')
    data=read(OUT/'predictions.csv')
    assert len(data)==2*6*5*len(modes)
    for r in v1:
        if r['method']!='adaptive':
            data.append(dict(r,mode=r['method']))
    for r in data:
        i=r['clip']
        assert (r['count']=='')==(i=='2')
        if r['mode'] in modes:
            g,k,m,s=r['group'],r['held_out'],r['mode'],r['seed']
            log=json.loads((OUT/f'logs/{g}_{k}_{m}_{s}.json').read_text())
            assert i in log['test'] and i not in log['dev'] and len(log['history'])==50
            _,detail=assess([samples[i]],Config(**log['best']),route if modes[m][0] else {})
            assert detail[0]['loss']==float(r['loss'])
    summary=[]
    for g in ('subject','view'):
        for m in labels:
            group=[r for r in data if r['group']==g and r['mode']==m]
            for post in ([False] if m in ('route','combined') else [False,True]):
                losses,errors,cadences=[],[],[]
                for r in group:
                    i=r['clip']
                    count=route[i]['count'] if post and i in route else r['count']
                    if count=='':
                        losses.append(1.)
                        continue
                    err=abs(int(count)-int(r['reference']))
                    losses.append(min(1.,err/int(r['reference'])))
                    errors.append(err)
                    cadences.append(err*60/duration[i])
                summary.append(dict(split=g,method=m,post=int(post),loss_pct=100*np.mean(losses),
                             mae=np.mean(errors),cadence_mae=np.mean(cadences),valid_rate=len(errors)/len(group)))
    save('comparison.csv',summary)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(10,6.6),layout='constrained')
    for ax,g,title in zip(axes,('subject','view'),('跨人留出','跨视角留出')):
        sel=['baseline','random','fixed','control','optimizer']
        for j,post in enumerate([0,1]):
            vals=[next(r['loss_pct'] for r in summary if r['split']==g and r['method']==m and r['post']==post) for m in sel]
            bars=ax.bar(np.arange(len(sel))+(j-.5)*.38,vals,.38,color=['#2b5571','#138476'][j],
                        label=['冻结配置','冻结后加单侧规则'][j])
            ax.bar_label(bars,fmt='%.1f',padding=2)
            print(g,post,np.round(vals,2))
        ax.set(xticks=range(len(sel)),xticklabels=[labels[m] for m in sel],ylabel='平均损失（%）',ylim=(0,70))
        ax.set_title(title+'   /   数值越低越好',loc='left')
        ax.axhline(100/6,color='#c6672e',ls='--',label='视频 2 失效下限')
        ax.legend(frameon=False,ncol=3,loc='upper right')
    fig.savefig(OUT/'comparison.png',dpi=200)
    fig.savefig(OUT/'comparison.svg')
    from PIL import Image
    im=Image.open(OUT/'comparison.png')
    im.thumbnail((640,430))
    im.save(OUT/'preview.png')


if __name__=='__main__':
    main()

