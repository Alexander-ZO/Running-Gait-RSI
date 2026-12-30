"""按拍摄编号处理六段非同步视频。输出留在本地，不在盲标界面显示算法结果。"""
from run_baseline import DATA, infer, save_csv, OUT
import json

CLIPS = [('clip'+str(i),person,view,speed) for i,(person,view,speed) in enumerate([
    ('A','back',3),('A','front',3),('B','side',6),
    ('A','side',3),('B','front',6),('B','back',6)],1)]


def main():
    config = dict(model_settings=dict(model_complexity=1, smooth_landmarks=True),
                  visibility_threshold=.5)
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA/'processed').mkdir(exist_ok=True)
    inventory = []
    for number, (prefix, subject, view, speed) in enumerate(CLIPS, 1):
        path, = (DATA/'raw/treadmill').glob(prefix + '*.mp4')
        rows, meta = infer(path, config['model_settings'], config['visibility_threshold'])
        if meta['decoded'] != meta['declared']:
            raise ValueError(f'视频 {number} 解码帧数不一致')
        inventory.append(dict(number=number, subject=subject, view=view, speed_kmh=speed,
                              **meta))
        print(number, meta['decoded'], meta['pose_frames'], meta['both_ankles'], flush=True)
    save_csv(OUT/'treadmill_private.csv', inventory)
    # 分开保存质量信息，避免标注时看到自动计数。
    save_csv(DATA/'treadmill_quality.csv',
             [{k:v for k,v in r.items() if k != 'candidates'} for r in inventory])


if __name__ == '__main__':
    main()

