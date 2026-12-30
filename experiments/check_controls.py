"""仅模拟数据。三种搜索方式与不同代际策略的等预算复测，不能用作真人结果。"""
from check_loop import ROOT,fixture,search,np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    dest=ROOT/'results/synthetic/controls'
    dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for mode,title in [('random','随机搜索'),('fixed','固定策略'),('adaptive','自适应策略')]:
        curves=[]
        for seed in range(5):
            report=search(fixture(),seed=seed,adaptive=mode=='adaptive',random_search=mode=='random')
            (dest/f'{mode}_{seed}.json').write_text(json.dumps(report,allow_nan=False))
            curves.append(np.maximum.accumulate([report['initial_score']]+[r['candidate_score'] for r in report['history']]))
            if mode=='adaptive':
                # 以相同的模拟扰动轨迹、相同种子及基线重启，隔离历史状态。
                name,(ankle,hip),fps,count=fixture()[0]
                other=[('synthetic_shift',(ankle+12*np.sin(np.arange(600)*.72),hip),fps,count)]
                states=[report['initial_state']]+[r['state'] for r in report['history'][9::10]]
                replay={10*j:search(other,budget=20,seed=seed+100,state=s) for j,s in enumerate(states)}
                (dest/f'replay_{seed}.json').write_text(json.dumps(replay,allow_nan=False))
        ax.plot(np.mean(curves,axis=0),label=title)
        print(mode,np.mean(curves,axis=0)[-1])
    ax.set(title='模拟轨迹流程自检（非真人实验）',xlabel='候选评价次数',ylabel='历史最佳得分（5 个种子均值）')
    ax.legend()
    fig.savefig(dest/'simulation.png',dpi=160)


if __name__=='__main__':
    main()
