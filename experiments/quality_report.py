"""只检查姿态跟踪质量，不加载人工记录或统计步数。"""
from pathlib import Path
import sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rsi.quality import runs,fill_short,extract

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    dest=ROOT/'results/quality'
    dest.mkdir(exist_ok=True)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    fig,axes=plt.subplots(2,1,figsize=(10,5.5))
    stats=[]
    colors=['#becad4','#d69638','#097972']
    for ax,m in zip(axes,[m for m in read(ROOT/'data/treadmill_quality.csv') if m['number'] in ('2','4')]):
        n=m['number']
        layers=[]
        for method,path in [('原始跟踪',ROOT/'data/processed'/(m['video']+'.csv')),('逐帧重检',dest/f'static_{n}.csv')]:
            rows=read(path)
            assert len(rows)==int(m['decoded'])
            ankle,_=extract(rows)
            ok=np.isfinite(ankle)
            pose=np.array([r['pose_detected']=='True' for r in rows])
            fixed=np.isfinite(fill_short(ankle,2))
            for i,side in enumerate(('左踝','右踝')):
                layers.append(np.where(ok[i],2,pose.astype(int)))
                stats.append(dict(clip=n,method=method,side=side,total=len(rows),valid=int(ok[i].sum()),
                    both=int(ok.all(axis=0).sum()),no_pose=int((~pose).sum()),
                    longest_gap=max((b-a for a,b in runs(~ok[i])),default=0),
                    interpolated=int((fixed[i]&~ok[i]).sum())))
                print(*stats[-1].values())
        sec=float(m['seconds'])
        ax.imshow(layers,cmap=ListedColormap(colors),vmin=0,vmax=2,aspect='auto',interpolation='nearest',extent=(0,sec,4,0))
        ax.set_yticks([.5,1.5,2.5,3.5],['原始 · 左踝','原始 · 右踝','重检 · 左踝','重检 · 右踝'])
        ax.set_title('视频'+n+'   '+('正面' if n=='2' else '侧面'),loc='left')
        ax.axhline(2,color='white',lw=2)
    axes[-1].set_xlabel('时间（秒）')
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,['人体未检出','踝点未通过质量筛选','踝点有效'])],loc='upper center',ncol=3,frameon=False)
    fig.subplots_adjust(left=.13,top=.86,hspace=.52,bottom=.11)
    fig.savefig(dest/'tracking.png',dpi=180)
    with (dest/'gaps.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)

if __name__=='__main__':
    main()
