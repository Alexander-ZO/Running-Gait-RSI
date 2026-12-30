"""按 RSI 输入契约实现的最小视频适配器。主入口见 run_treadmill.py。"""
import csv
import hashlib
from pathlib import Path
import cv2
import mediapipe as mp

DATA = Path(__file__).resolve().parents[1] / 'data'
OUT = DATA.parent / 'results/baseline'


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_frame_record(points, index, fps, width, height, threshold):
    """只导出纵向信号。画面外、低置信或失踪的关节都标记为无效。"""
    row = {'frame_index': index}
    for side in ('left', 'right'):
        for joint in ('ankle', 'hip'):
            key = side + '_' + joint
            pos = mp.solutions.pose.PoseLandmark[key.upper()].value
            pt = points[pos] if points is not None else None
            ok = pt is not None and pt.visibility >= threshold and 0 <= pt.x < 1 and 0 <= pt.y < 1
            row[key+'_valid'] = ok
            row[key+'_y_px'] = pt.y * height if ok else None
    return row


def infer(path, settings, threshold):
    cap = cv2.VideoCapture(str(path))
    rows = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0:
            raise ValueError(path)
        with mp.solutions.pose.Pose(**settings) as model:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pose = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
                rows.append(make_frame_record(pose.landmark if pose else None, len(rows),
                                              fps, frame.shape[1], frame.shape[0], threshold))
    finally:
        cap.release()
    if not rows or len(rows) != total:
        raise ValueError('请检查视频完整性与帧数')
    save_csv(DATA/'processed'/(path.stem+'.csv'), rows)
    meta = dict(video=path.stem, fps=fps, declared=total, decoded=len(rows),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=len(rows)/fps,
                pose_frames=sum(any(r[k+'_valid'] for k in ('left_ankle','right_ankle','left_hip','right_hip')) for r in rows),
                both_ankles=sum(r['left_ankle_valid'] and r['right_ankle_valid'] for r in rows))
    return rows, meta


if __name__ == '__main__':
    from run_treadmill import main
    main()

