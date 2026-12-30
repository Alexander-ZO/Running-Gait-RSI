"""独立帧姿态重检，只输出质量诊断所需数据，不覆盖原始轨迹。"""
from run_baseline import DATA, OUT, save_csv, make_frame_record, cv2, mp
import csv


def main():
    dest=OUT.parent/'quality'
    dest.mkdir(exist_ok=True)
    with (DATA/'treadmill_quality.csv').open(encoding='utf-8-sig') as f:
        clips=list(csv.DictReader(f))
    for meta in clips:
        if meta['number'] not in ('2','4'):
            continue
        video=DATA/'raw/treadmill'/(meta['video']+'.mp4')
        cap=cv2.VideoCapture(str(video))
        rows=[]
        try:
            with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1,
                                       min_detection_confidence=.5) as model:
                while True:
                    ok,bgr=cap.read()
                    if not ok:
                        break
                    result=model.process(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).pose_landmarks
                    rows.append(make_frame_record(result.landmark if result else None,len(rows),
                                float(meta['fps']),bgr.shape[1],bgr.shape[0],.5))
        finally:
            cap.release()
        if len(rows)!=int(meta['decoded']):
            raise ValueError('解码帧数不符')
        save_csv(dest/('static_'+meta['number']+'.csv'),rows)
        print(meta['number'],len(rows),sum(r['left_ankle_valid'] and r['right_ankle_valid'] for r in rows),flush=True)


if __name__=='__main__':
    main()
