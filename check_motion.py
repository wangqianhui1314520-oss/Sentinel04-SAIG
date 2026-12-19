"""运行 python -B -X utf8 check_motion.py。仅读本地图片，输出未筛选的实测。"""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import detector
import motion


def run(paths, seconds):
    times, alerts, counts, usable, state, rows = [], [], [], [], {}, []
    for n, path in enumerate(paths):
        t = n*seconds
        clock = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        people = detector.detect(bgr)
        out = motion.step(bgr, people, state, t, {"dwell": 10})
        times.append((time.perf_counter() - clock) * 1000)
        counts.append(len(people))
        usable.append(out.get("pairs", sum(b["torsoDegrees"] is not None for b in out["boxes"])
                              if motion.TASK == 3 else 0))
        rows.append(out)
        json.dumps([out, state], allow_nan=False)
        if out["alarm"]:
            alerts.append(path.name)
    print(f"{paths[0].name}–{paths[-1].name} | 间隔 {seconds:g}s | 提示={alerts} | "
          f"行人框={counts} | 可评估躯干或邻近对={usable} | 耗时ms={[round(v) for v in times]}")
    return alerts, times, rows


def main():
    size = motion.TASK
    fall = size == 3
    demo = sorted((ROOT/"demo").glob("*.jpg"))
    ctrl = sorted((ROOT/"controls").glob("*.jpg"))
    assert len(demo) == len(ctrl) == size**2, "缺少图组文件"
    print(f"#{size:02d} | 本地合成静态图组回归，不作为比赛总体准确率")
    print("计时含读取 JPEG、解码、YOLOX-S、RTMPose-t 与规则；首张含两模型初始化。")
    alarms, times, rows = run(demo, 2 if fall else .5)
    assert alarms == (["09.jpg"] if fall else ["07.jpg"]), alarms
    if fall:
        assert [row["duration"] for row in rows[3:]] == [0,2,4,6,8,10]
    else:
        center = demo.index(ROOT/"demo"/alarms[0])
        before, after = demo[center-5:center], demo[center+1:center+6]
        assert len(before) == len(after) == 5
        print("可用前后图号（不代表已测试导出）：",
              [p.stem for p in before], [p.stem for p in after])
    labels = (["蹲下拍照", "坐姿", "系鞋带"] if fall
              else ["拥抱", "打闹击掌", "双人舞", "同步表演"])
    false_alarms = []
    for i, label in enumerate(labels):
        print("正常动作对照:", label)
        found, dur, _ = run(ctrl[i*size:i*size+size], 5 if fall else .5)
        times.extend(dur)
        if found:
            false_alarms.append(label)
    print(f"正常组提示 {len(false_alarms)}/{len(labels)}：{false_alarms}")
    print(f"共 {len(times)} 张，冷启动首张 {times[0]:.1f} ms，后续中位 {np.median(times[1:]):.1f} ms，"
          f"全部最大 {max(times):.1f} ms；≤1秒 {sum(t <= 1000 for t in times)}/{len(times)}")
    print("PASS：合成正例触发时序；对照组提示及耗时仅作观测，不等于精度验收。")


if __name__ == "__main__":
    main()
