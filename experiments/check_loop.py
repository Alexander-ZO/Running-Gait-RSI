"""纯模拟轨迹的闭环自检，不访问任何人工标注或真实视频。"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rsi.loop import search


def fixture():
    # 20 个同侧周期，两脚错相半个周期，叠加可重复的共同运动干扰。
    x = np.arange(600)*2*np.pi/30
    hip = np.stack([400+30*np.cos(3*x)]*2)
    ankle = hip+250+np.stack([40*np.cos(x),-40*np.cos(x)])
    return [('synthetic_only',(ankle,hip),30,40)]


if __name__=='__main__':
    dest = ROOT/'results'/'synthetic'
    dest.mkdir(parents=True,exist_ok=True)
    for mode in ('fixed','adaptive'):
        report = search(fixture(),adaptive=mode=='adaptive')
        (dest/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        print(mode,report['initial_score'],report['score'],report['version'])
