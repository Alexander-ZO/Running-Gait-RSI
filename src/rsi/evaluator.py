"""在缓存的双踝、双髋纵坐标上检测周期候选。缺失坐标使用 NaN。"""
from dataclasses import dataclass
import numpy as np
from .quality import fill_short,quality
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class Config:
    feature: str = 'ankle'
    smooth: int = 1
    window: float = 1/6
    interval: float = 0
    prominence: float = 0
    gap: int = 0
    filter_type: str = "median"


def detect(track, fps, cfg):
    """返回候选数量和可用比例。无可用窗口时返回 None，避免误报零步。"""
    ankle, hip = (fill_short(v,cfg.gap) for v in track)
    signal = {'ankle': ankle, 'relative': ankle-hip,
              'difference': ankle-ankle[::-1], 'single': ankle}[cfg.feature]
    if cfg.feature == "single":
        # 仅选择原始有效帧较多的一侧，按左右交替假设估计双侧总量。
        signal = ankle[[int(np.argmax(quality(track)[0]))]]
    radius = max(1,round(fps*cfg.window))
    total, usable = 0, 0
    for series in signal:
        # 在每段连续有效区间内滤波，不跨越定位丢失的帧。
        bounds = np.flatnonzero(np.diff(np.r_[False,np.isfinite(series),False]))
        for start,end in bounds.reshape(-1,2):
            if end-start <= 2*radius:
                continue
            usable += end-start-2*radius
            segment = series[start:end]
            if cfg.filter_type=='mean':
                y = np.convolve(np.pad(segment,cfg.smooth//2,mode='edge'),
                                np.ones(cfg.smooth)/cfg.smooth,mode='valid')
            else:
                y = median_filter(segment,cfg.smooth,mode='nearest')
            w = sliding_window_view(y,2*radius+1)
            center = w[:,radius]
            ix = np.flatnonzero((center<w[:,:radius].min(axis=1)) &
                                (center<w[:,radius+1:].min(axis=1)))+radius
            if cfg.prominence or cfg.interval:
                peaks,_ = find_peaks(-y,distance=max(1,round(fps*cfg.interval)),
                                     prominence=cfg.prominence*np.ptp(y))
                ix = np.intersect1d(peaks,ix)
            total += len(ix)
    if cfg.feature=="single":
        total *= 2
    return (total if usable else None), usable/signal.size


def evaluate(samples,cfg):
    """每段等权，不能定位的片段计满额损失。仅评价计数，不推断触地时刻。"""
    details = []
    for name, track, fps, ref in samples:
        if ref<=0 or fps<=0:
            raise ValueError('本实验要求正参考计数与正帧率')
        count,coverage = detect(track,fps,cfg)
        rates,both=quality(track)
        # 不以插值后的点冒充观测。单侧推断要求至少一侧可靠。
        status='ok'
        if count is None or max(rates)<.5:
            status='insufficient'
            count=None
        elif min(rates)<.5:
            status='asymmetric'
        delta = None if count is None else count-ref
        loss = 1.0 if delta is None else min(1.,abs(delta)/ref)
        details.append(dict(clip=name,count=count,reference=ref,error=delta,
                            coverage=coverage,loss=loss,status=status,both_observed=float(both)))
    if not details:
        raise ValueError('没有评价样本')
    return 1-sum(d['loss'] for d in details)/len(details),details
