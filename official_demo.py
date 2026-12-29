"""
官方示例运行脚本

功能：
1. 加载 Ultralytics YOLO 官方预训练模型；
2. 对官方示例图片进行目标检测；
3. 输出检测框、类别和置信度；
4. 保存检测结果图片。

运行命令：
    conda activate yolo_env
    python official_demo.py
"""

from ultralytics import YOLO


def main():
    # 第一次运行时会自动下载 yolov8n.pt
    model = YOLO("yolov8n.pt")

    # 使用官方文档中的示例图片
    results = model(
        source="bus.jpg",
        save=True,
        conf=0.25
    )

    # 打印检测结果
    for result in results:
        print("检测到的目标：")
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            print(
                f"类别：{class_name}，"
                f"置信度：{confidence:.4f}，"
                f"检测框：{box.xyxy[0].tolist()}"
            )

    print("\n官方示例运行完成。")
    print("检测结果已保存到 runs/detect/predict 目录。")


if __name__ == "__main__":
    main()
