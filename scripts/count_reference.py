"""双轮一致的整段计数参考，独立于事件时刻复核草稿。"""
import csv
from check_labels import DATA, audit, rows


def main():
    for stage in ('round1','round2'):
        audit(stage)
    result=[]
    for m in rows(DATA/'treadmill_quality.csv'):
        n=m['number']
        folder=DATA/'annotations/treadmill'/('clip_'+n)
        a,b=[rows(folder/f'round{i}.csv') for i in (1,2)]
        if any(r['confirmed']!='1' for r in a+b) or len(a)!=len(b):
            raise ValueError(f'视频 {n} 存疑或计数不一致，需人工核对数量')
        boundary=any(int(r['frame_index'])==0 for r in a+b)
        result.append(dict(clip=n,subject=m['subject'],view=m['view'],speed_kmh=m['speed_kmh'],
                           round1=len(a),round2=len(b),reference_count=len(a),
                           duration_s=m['seconds'],cadence_spm=round(60*len(a)/float(m['seconds']),2),
                           first_frame_flag=int(boundary),exclude_first_sensitivity=len(a)-int(boundary)))
    with (DATA/'annotations/count_reference.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)


if __name__=='__main__':
    main()
