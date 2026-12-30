"""从 MP4 视频流读取显示时间戳。按显示顺序排列，避免把编码顺序当作帧号。"""
from fractions import Fraction
import subprocess
import sys
from run_treadmill import CLIPS, DATA, save_csv


def main(ffmpeg):
    records = []
    for number, (prefix, *_) in enumerate(CLIPS, 1):
        path, = (DATA/'raw/treadmill').glob(prefix+'*.mp4')
        lines = subprocess.check_output([ffmpeg, '-loglevel', 'error', '-i', str(path),
                  '-map', '0:v:0', '-c', 'copy', '-f', 'framecrc', '-'], text=True).splitlines()
        tick = Fraction(next(x for x in lines if x.startswith('#tb 0:')).split()[-1])
        pts = sorted(int(x.split(',')[2]) for x in lines if x.startswith('0,'))
        times = [float((t-pts[0])*1000*tick) for t in pts]
        gaps = [b-a for a, b in zip(times, times[1:])]
        if not gaps or min(gaps) <= 0:
            raise ValueError(f'视频 {number} 时间戳不完整')
        print(number, len(times), round(min(gaps),3), round(max(gaps),3),sum(g>50 for g in gaps))
        records.extend(dict(number=number, frame_index=i, time_ms=round(t,4))
                       for i,t in enumerate(times))
    save_csv(DATA/'treadmill_timestamps.csv', records)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'ffmpeg')
