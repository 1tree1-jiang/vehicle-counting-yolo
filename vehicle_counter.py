"""
基于 Ultralytics YOLO 的道路车辆自动计数系统

功能：
1. 读取视频或摄像头；
2. 使用 YOLO 检测汽车、摩托车、公交车和卡车；
3. 使用 ByteTrack 为车辆分配唯一 ID；
4. 根据车辆检测框底边中点判断是否越过计数线；
5. 按车辆类别统计数量；
6. 保存带标注的结果视频；
7. 保存 CSV 统计结果。

运行命令：
    conda activate yolo_env
    python vehicle_counter.py

注意：
    请根据自己的视频分辨率调整 COUNT_LINE。
    按 q 键退出程序。
"""

import csv
import os
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO

# ===================== 基础配置 =====================
# 视频文件路径。如果使用摄像头，可改为 0 或 1。
VIDEO_PATH = "test.mp4"

# 输出文件路径
OUTPUT_VIDEO = "output/count_result.mp4"
OUTPUT_CSV = "output/count_result.csv"

# YOLO 模型。第一次运行时会自动下载。
MODEL_PATH = "yolov8n.pt"

# COCO 数据集中的车辆类别：
# 2 = car，3 = motorcycle，5 = bus，7 = truck
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# 检测置信度阈值
CONF_THRESHOLD = 0.35

# 计数线：格式为 [(x1, y1), (x2, y2)]
# 请根据测试视频中车辆经过的位置修改。
COUNT_LINE = [(100, 400), (1100, 400)]

# 保存每个车辆 ID 上一帧的中心点
previous_points = {}

# 已经完成计数的车辆 ID，防止同一辆车重复计数
counted_ids = set()

# 按类别统计
class_count = defaultdict(int)
total_count = 0


def point_side(point, line_start, line_end):
    """
    判断点位于计数线的哪一侧。

    返回值大于 0 表示在线的一侧，小于 0 表示另一侧，等于 0 表示在线上。
    """
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end

    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def has_crossed(prev_point, current_point, line_start, line_end):
    """
    判断车辆中心点是否从计数线一侧移动到另一侧。
    """
    side_prev = point_side(prev_point, line_start, line_end)
    side_current = point_side(current_point, line_start, line_end)

    # 两侧符号相反，说明车辆跨越了计数线
    return side_prev * side_current < 0


def main():
    global total_count

    # 创建输出目录
    os.makedirs("output", exist_ok=True)

    # 加载官方 YOLO 模型
    model = YOLO(MODEL_PATH)

    # 打开视频或摄像头
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("无法打开视频或摄像头，请检查 VIDEO_PATH。")
        return

    # 获取视频参数
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 如果视频帧率异常，使用 25 FPS 作为默认值
    if fps <= 0:
        fps = 25

    # 创建结果视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    line_start, line_end = COUNT_LINE
    frame_count = 0
    start_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1

        # 使用 Ultralytics 官方跟踪功能。
        # persist=True 表示在连续帧之间保持跟踪状态。
        results = model.track(
            frame,
            persist=True,
            conf=CONF_THRESHOLD,
            classes=list(VEHICLE_CLASSES.keys()),
            tracker="bytetrack.yaml",
            verbose=False
        )

        result = results[0]

        # 绘制计数线
        cv2.line(
            frame,
            line_start,
            line_end,
            (0, 255, 255),
            3
        )

        # 检查是否存在检测框和跟踪 ID
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().numpy()
            classes = result.boxes.cls.int().cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, track_id, cls_id, confidence in zip(
                boxes, ids, classes, confidences
            ):
                x1, y1, x2, y2 = map(int, box)

                # 使用检测框底边中点作为车辆中心点
                center_x = int((x1 + x2) / 2)
                center_y = y2
                current_point = (center_x, center_y)

                # 绘制检测框
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                class_name = VEHICLE_CLASSES.get(cls_id, "unknown")
                label = f"ID:{track_id} {class_name} {confidence:.2f}"

                # 绘制类别、ID 和置信度
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                # 判断是否越过计数线
                if track_id in previous_points and track_id not in counted_ids:
                    prev_point = previous_points[track_id]

                    if has_crossed(
                        prev_point,
                        current_point,
                        line_start,
                        line_end
                    ):
                        counted_ids.add(track_id)
                        class_count[class_name] += 1
                        total_count += 1

                # 更新当前车辆 ID 的位置
                previous_points[track_id] = current_point

        # 计算当前 FPS
        elapsed = time.time() - start_time
        current_fps = frame_count / elapsed if elapsed > 0 else 0

        # 绘制统计信息
        info_texts = [
            f"Total: {total_count}",
            f"Car: {class_count['car']}",
            f"Bus: {class_count['bus']}",
            f"Truck: {class_count['truck']}",
            f"Motorcycle: {class_count['motorcycle']}",
            f"FPS: {current_fps:.1f}"
        ]

        for i, text in enumerate(info_texts):
            cv2.putText(
                frame,
                text,
                (20, 40 + i * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # 显示结果
        cv2.imshow("Vehicle Counting", frame)

        # 保存结果视频
        writer.write(frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 释放资源
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # 保存 CSV 统计结果
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["车辆类别", "数量"])

        for vehicle, number in class_count.items():
            csv_writer.writerow([vehicle, number])

        csv_writer.writerow(["总计", total_count])

    # 终端输出
    print("\n========== 统计结果 ==========")
    print(f"总车辆数：{total_count}")
    for vehicle, number in class_count.items():
        print(f"{vehicle}: {number}")

    print(f"结果视频：{OUTPUT_VIDEO}")
    print(f"统计表格：{OUTPUT_CSV}")


if __name__ == "__main__":
    main()
