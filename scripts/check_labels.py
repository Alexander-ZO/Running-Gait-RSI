"""只读核对每段视频、JSON、导出 CSV 与原始时间戳。"""
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/'data'


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def audit(stage='round1'):
    times = rows(DATA/'treadmill_timestamps.csv')
    meta = rows(DATA/'treadmill_quality.csv')
    if sorted(m['number'] for m in meta) != list('123456'):
        raise ValueError('视频编号不完整')
    for m in meta:
        n = m['number']
        base = DATA/'annotations/treadmill'/('clip_'+n)/stage
        obj = json.loads(base.with_suffix('.json').read_text(encoding='utf-8-sig'))
        video = DATA/'raw/treadmill'/(m['video']+'.mp4')
        if not (obj['sealed'] and obj['stage']==stage and
                hashlib.sha256(video.read_bytes()).hexdigest()==m['sha256']==obj['sha256']):
            raise ValueError(f'{n} 未封存或视频不匹配')
        ts = {r['frame_index']:float(r['time_ms']) for r in times if r['number']==n}
        records = rows(base.with_suffix('.csv'))
        events = obj['events']
        if not events or len(records)!=len(events) or {r['frame_index']:r['foot'] for r in records}!=events:
            raise ValueError(f'{n} 导出数据和原记录不一致')
        for r in records:
            i,c = r['frame_index'],r['foot']
            if not (r['clip']==n and r['stage']==stage and c in ('L','R','X','U')
                    and r['confirmed']==str(int(c!='U')) and 0<=int(i)<int(m['decoded'])
                    and abs(ts[i]-float(r['time_ms']))<0.001):
                raise ValueError(f'{n} 帧 {i} 记录异常')
        print(n,stage,len(events),'首帧边界待核' if '0' in events else 'OK')


if __name__=='__main__':
    audit()
