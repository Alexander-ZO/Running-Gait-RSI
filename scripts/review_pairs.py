"""两轮的顺序和侧别完全一致时，按序诊断时间偏差，不改动原始标注。"""
import csv
from collections import Counter
import statistics
import cv2
import numpy as np
from check_labels import DATA, audit, rows


def main():
    audit()
    audit('round2')
    out=DATA.parent/'results'/'annotation_check'
    out.mkdir(parents=True,exist_ok=True)
    table=[]
    hist=Counter()
    page=['''<!doctype html><meta charset="utf-8"><title>两轮标注复核</title>
<style>body{font:16px/1.6 "Microsoft Yahei";max-width:1100px;margin:24px auto;background:#f1f5f7;color:#17344a}
section{padding:16px;background:white;margin:15px 0}img{width:100%}nav{position:sticky;top:0;background:#143550;padding:10px}a{color:white;margin:10px}h2{scroll-margin-top:60px}</style>
<h1>跑步机步态 · 两轮标注复核</h1>
<p>只读清单，帧号从 0 开始。每组按时间先后排列，取鞋底首次可见接触的一帧。在标注工具中回看并标一次。首帧若已着地且看不到接触过程，不补记。无法判断时用 U。完成前检查整段。</p>
<nav>''' + ''.join(f'<a href="#v{i}">视频 {i}</a>' for i in range(1,7))+'</nav>']
    all_d=[]
    for m in rows(DATA/'treadmill_quality.csv'):
        n=m['number']
        base=DATA/'annotations/treadmill'/('clip_'+n)
        a,b=[sorted((int(r['frame_index']),r['foot']) for r in rows(base/f'round{j}.csv')) for j in (1,2)]
        if [v for _,v in a]!=[v for _,v in b] or any(v not in ('L','R') for _,v in a):
            raise ValueError('需改用独立事件匹配，不能按序比较')
        diff=[abs(x-y) for (x,_),(y,_) in zip(a,b)]
        if max(diff)>4 or min(j-i for seq in (a,b) for (i,_),(j,_) in zip(seq,seq[1:]))<=2*max(diff)-1:
            print('检查配对间隔',n)
        hist.update(diff)
        all_d.extend(diff)
        tasks=[]
        for (x,c),(y,_) in zip(a,b):
            if abs(x-y)>2 or min(x,y)==0:
                reason='首帧边界' if min(x,y)==0 else '时间差'
                tasks.append((x,y,c,reason))
                table.append((n,c,x,y,abs(x-y),reason))
        page.append(f'<h2 id="v{n}">视频 {n}　每轮 {len(a)} 次，超出容差 {sum(z>2 for z in diff)} 对</h2>')
        wanted={i for x,y,_,_ in tasks for i in range(max(0,min(x,y)-2),max(x,y)+3)}
        cap=cv2.VideoCapture(str(DATA/'raw/treadmill'/(m['video']+'.mp4')))
        cache={}
        for i in range(int(m['decoded'])):
            ok,im=cap.read()
            if not ok:raise ValueError(n)
            if i in wanted:
                h,w=im.shape[:2]
                tile=cv2.resize(im[int(h*.43):,int(w*.17):int(w*.83)],(186,288))
                cv2.rectangle(tile,(0,0),(65,24),(24,40,55),-1)
                cv2.putText(tile,str(i),(5,18),0,.55,(255,255,255),1,cv2.LINE_AA)
                cache[i]=tile
        cap.release()
        for x,y,c,reason in tasks:
            side='左脚' if c=='L' else '右脚'
            frames=[cache[i] for i in range(max(0,min(x,y)-2),max(x,y)+3) if i in cache]
            file=f'clip{n}_{x}_{y}.jpg'
            if not cv2.imwrite(str(out/file),np.hstack(frames)):
                raise OSError(file)
            page.append(f'<section><b>{reason}　{side}　第一轮 {x} 帧 / 第二轮 {y} 帧</b><br><img loading="lazy" src="{file}"></section>')
    (out/'review.html').write_text('\n'.join(page),encoding='utf-8')
    with (out/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['视频','侧别','第一轮帧','第二轮帧','绝对帧差','原因'])
        w.writerows(table)
    print(hist,statistics.median(all_d),statistics.mean(all_d),len(table))


if __name__=='__main__':
    main()
