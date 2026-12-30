"""两种独立预处理，保留所有帧及原坐标系，仅以关键点覆盖率评估。"""
from run_baseline import DATA, OUT, save_csv, make_frame_record, cv2, mp
import csv

def main():
    dest=OUT.parent/'real_v2'
    dest.mkdir(exist_ok=True)
    with (DATA/'treadmill_quality.csv').open(encoding='utf-8-sig') as f:
        meta=next(x for x in csv.DictReader(f) if x['number']=='2')
    quality=[]
    for name,confidence in [('crop',.5),('relaxed',.25)]:
        cap=cv2.VideoCapture(str(DATA/'raw/treadmill'/(meta['video']+'.mp4')))
        rows=[]
        with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=confidence,
                                    min_tracking_confidence=confidence) as model:
            while True:
                ok,bgr=cap.read()
                if not ok:break
                h,w=bgr.shape[:2]
                x,y=(w//8,h//6) if name=='crop' else (0,0)
                img=bgr[y:h-y,x:w-x]
                result=model.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).pose_landmarks
                if result:
                    for lm in result.landmark:
                        lm.x=(lm.x*img.shape[1]+x)/w
                        lm.y=(lm.y*img.shape[0]+y)/h
                rows.append(make_frame_record(result.landmark if result else None,len(rows),float(meta['fps']),w,h,.5))
        cap.release()
        assert len(rows)==int(meta['decoded'])
        save_csv(dest/(name+'_2.csv'),rows)
        quality.append(dict(method=name,total=len(rows),pose=sum(r['pose_detected'] for r in rows),
            left=sum(r['left_ankle_valid'] for r in rows),right=sum(r['right_ankle_valid'] for r in rows),
            both=sum(r['left_ankle_valid'] and r['right_ankle_valid'] for r in rows)))
        print(quality[-1],flush=True)
    save_csv(dest/'quality.csv',quality)
if __name__=='__main__':
    main()
