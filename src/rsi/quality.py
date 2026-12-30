"""按帧保留缺失信息。只插补两端都有观测的短缺口。"""
import numpy as np


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def fill_short(track,limit):
    values=np.array(track,dtype=float,copy=True)
    if not limit:
        return values
    for side in values:
        for i,j in runs(~np.isfinite(side)):
            if i>0 and j<len(side) and j-i<=limit:
                side[i:j]=np.linspace(side[i-1],side[j],j-i+2)[1:-1]
    return values


def extract(rows):
    def axis(part):
        return np.array([[float(r[k+'_y_px']) if r[k+'_valid']=='True' else np.nan
                          for r in rows] for k in ('left_'+part,'right_'+part)])
    return axis('ankle'),axis('hip')


def quality(track):
    valid=np.isfinite(track[0])
    return valid.mean(axis=1),valid.all(axis=0).mean()
