"""仅作视频2的可观测性诊断。所有推理均在本机进行。"""
from run_baseline import cv2,mp,DATA,save_csv
from run_real import read,ROOT
import numpy as np
import onnxruntime as ort

OUT=ROOT/'results/real_v3'


def yolo(frame,model):
    # 等比例缩放并补边，将踝点映射回原画面。
    h,w=frame.shape[:2]
    k=640/max(h,w)
    a,b=round(k*w),round(k*h)
    x,y=(640-a)//2,(640-b)//2
    pad=np.full((640,640,3),114,np.uint8)
    pad[y:y+b,x:x+a]=cv2.resize(frame,(a,b))
    blob=cv2.dnn.blobFromImage(pad,1/255,swapRB=True)
    det=model.run(None,{model.get_inputs()[0].name:blob})[0][0].T
    row=det[det[:,4].argmax()]
    return [((u-x)/a,(v-y)/b,min(c,row[4])) for u,v,c in row[5:].reshape(17,3)[15:]]


def run():
    m=next(r for r in read(DATA/'treadmill_quality.csv') if r['number']=='2')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    net=ort.InferenceSession(str(OUT/'model.onnx'),opts,providers=['CPUExecutionProvider'])
    for name,n in [('yolo',0),('heavy',2),('full',1)]:
        cap=cv2.VideoCapture(str(DATA/'raw/treadmill'/(m['video']+'.mp4')))
        pose=mp.solutions.pose.Pose(model_complexity=n) if n else None
        rows=[]
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                if pose:
                    points=pose.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).pose_landmarks
                    pair=[(p.x,p.y,p.visibility) for p in points.landmark[27:29]] if points else [(0,0,0)]*2
                else:
                    pair=yolo(frame,net)
                row=dict(frame=len(rows))
                for side,(x,y,c) in zip(('left','right'),pair):
                    row[side]=int(0<=x<=1 and 0<=y<=1 and c>=.5)
                    row[side+'_y']=y
                    row[side+'_score']=c
                row['both']=row['left']*row['right']
                rows.append(row)
        finally:
            cap.release()
            if pose: pose.close()
        assert len(rows)==int(m['decoded'])
        save_csv(OUT/(name+'_2.csv'),rows)
        print(name,len(rows),[sum(r[s] for r in rows) for s in ('left','right','both')],flush=True)


if __name__=='__main__': run()
