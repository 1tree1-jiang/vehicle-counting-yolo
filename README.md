```

\# 基于 YOLOv8 的道路车辆自动计数系统



\## 项目简介



本项目基于 Ultralytics YOLOv8 目标检测与 ByteTrack 目标跟踪技术，对道路监控视频中的车辆进行检测、跟踪和越线计数。程序能够识别汽车、公交车、卡车和摩托车，为每个车辆分配唯一 ID，并在车辆越过计数线时进行统计，同时输出标注视频和 CSV 统计表格。



\## 开发环境



\- 操作系统：Windows

\- Python：3.10

\- Conda 环境：yolo\_env

\- Ultralytics：8.4.264

\- OpenCV：根据实际安装版本填写

\- 视频处理库：OpenCV



\## 项目结构



```text

CV\_Vehicle\_Count/

├── official\_demo.py        # YOLOv8 官方图片检测示例

├── vehicle\_counter.py      # 车辆检测、跟踪与计数程序

├── requirements.txt         # Python 依赖库

├── README.md               # 项目说明文档

├── bus.jpg                  # 官方示例图片

├── test.mp4                 # 道路车辆测试视频

├── yolov8n.pt               # YOLOv8 预训练模型

├── screenshots/             # 实验运行截图

├── output/                  # 结果视频和 CSV 文件

└── runs/                    # 官方检测结果

```



\## 环境配置



创建并激活 Conda 环境：



```

conda create -n yolo\_env python=3.10 -y

conda activate yolo\_env

```



安装依赖：



```

pip install ultralytics opencv-python numpy

```



查看 Ultralytics 版本：



```

python -c "import ultralytics; print(ultralytics.\_\_version\_\_)"

```



\## 官方示例运行



将官方示例图片命名为 `bus.jpg`，放在项目根目录下，然后运行：



```

python official\_demo.py

```



程序会使用 `yolov8n.pt` 对 `bus.jpg` 进行目标检测，并将结果保存到：



```

runs/detect/predict

```



\## 车辆计数程序运行



将道路视频命名为 `test.mp4`，放在项目根目录下，然后运行：



```

python vehicle\_counter.py

```



程序会打开视频窗口，实时显示车辆检测框、跟踪 ID、计数线、车辆类别和统计数量。按 `q` 键可以退出视频窗口。



运行完成后，结果文件保存在：



```

output/count\_result.mp4

output/count\_result.csv

```



\## 运行结果



\### 1. 官方示例运行结果



使用 Ultralytics YOLOv8 对本地图片 `bus.jpg` 进行目标检测，模型成功检测到 1 个 person、2 个 car 和 2 个 bus，推理时间约为 42.7 ms。检测结果保存至 `runs/detect/predict` 目录。



\### 2. 车辆计数程序运行结果



使用 `test.mp4` 进行车辆检测、跟踪和越线计数。程序能够为车辆分配唯一 ID，在画面中绘制检测框、跟踪 ID、计数线和实时统计信息。



最终统计结果如下：



表格



| 车辆类别 | 数量 |

| --- | --- |

| car | 21 |

| bus | 0 |

| truck | 0 |

| motorcycle | 0 |

| \*\*总计\*\* | \*\*21\*\* |



程序运行过程中显示的实时 FPS 约为 13.1。处理后的视频保存为 `output/count\_result.mp4`，统计结果保存为 `output/count\_result.csv`。



\### 3. 运行截图

官方示例终端运行结果：



!\[官方示例终端运行结果](screenshots/01\_official\_terminal.png)



官方示例检测结果：



!\[官方示例检测结果](screenshots/02\_official\_result.jpg)



车辆计数实时画面：



!\[车辆计数实时画面](screenshots/03\_vehicle\_counting.png)



CSV 统计结果：



!\[CSV统计结果](screenshots/04\_csv\_result.png)



最终终端统计结果：



!\[最终终端统计结果](screenshots/05\_terminal\_count.png)



\## 功能说明



1\. 使用 YOLOv8 检测车辆目标。

2\. 使用 ByteTrack 为车辆分配唯一 ID。

3\. 只统计指定类别，包括 car、bus、truck 和 motorcycle。

4\. 通过计数线判断车辆是否越过统计区域。

5\. 使用已计数 ID 集合避免同一辆车重复计数。

6\. 实时显示车辆总数、分类数量和 FPS。

7\. 输出带标注的结果视频。

8\. 将分类统计结果保存为 CSV 文件。



\## 注意事项



\- 如果视频分辨率或车辆行驶方向发生变化，需要修改 `vehicle\_counter.py` 中的 `COUNT\_LINE` 坐标。

\- 如果出现同一辆车 ID 频繁切换的情况，可以调整跟踪参数或检测置信度。

\- 模型权重 `yolov8n.pt`、测试视频 `test.mp4` 和输出结果文件较大，不建议直接上传到 GitHub，应通过 `.gitignore` 忽略。





