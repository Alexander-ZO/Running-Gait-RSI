"""本地模拟复现 V3。输出每轮接受情况和完整决策依据。"""
from check_loop import fixture,ROOT,json
from src.rsi.v3 import search_v3

if __name__=='__main__':
    out=ROOT/'results/synthetic'
    out.mkdir(parents=True,exist_ok=True)
    run=search_v3(fixture(),7)
    (out/'v3.json').write_text(json.dumps(run,indent=2,allow_nan=False))
    for h in run['history']:
        print(h['iteration'],h['action'],round(h['reward'],5),h['accepted'])
    print('initial',run['initial'],'best',run['score'],'version',run['version'])
