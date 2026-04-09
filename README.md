智慧停车识别-地上地下空余停车位检测数据集，5369张，yolo和voc两种标注方式
图像尺寸:640*640
训练集图像数量:2317; 验证集图像数量:67； 测试集图像数量:30
类别名称: 每一类图像数 ，每一类标注数
occupied: 1958,3913
empty: 2046,3199
image num: 2414
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5eacb2925f784cc08dcb32c2bd0ed48f.png)


 YOLOv11 的训练代码，同学你可以直接参考使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1180c2cd17ea4876ab4d17995aa33770.png)

### 🅿️ 地上地下空余停车位检测数据集描述

| 项目 | 内容 |
| :--- | :--- |
| **数据集名称** | 地上地下空余停车位检测数据集 |
| **图像总数** | 5369 张 (标注文件对应 2414 张有效图像) |
| **图像尺寸** | 640×640 (已预处理) |
| **标注格式** | YOLO 格式 (.txt) 和 VOC 格式 (.xml) |
| **检测类别** | 2 类：`occupied` (占用), `empty` (空闲) |
| **类别统计** | **occupied**: 1958 张图, 3913 个标注**empty**: 2046 张图, 3199 个标注 |
| **数据划分** | 训练集: 2317 张验证集: 67 张测试集: 30 张 |
| **应用场景** | 智慧停车场管理、车位引导系统、车辆违停检测 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/987ee4a011e541a68e7f818093b2fab3.png)


### 🛠️ YOLOv11 训练代码

基于 Ultralytics 框架，这是目前训练 YOLO 系列模型最标准、最便捷的方式。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/43374cfdda224b1f8bf433511378ee04.png)

#### 1. 数据配置文件

首先，创建一个名为 `parking_data.yaml` 的文件。这个文件告诉模型数据在哪里以及有哪些类别。

```yaml
# parking_data.yaml

# 数据集根目录 (请修改为你解压后的实际路径)
path: /path/to/your/parking_dataset

# 训练集和验证集图片路径 (相对于 path)
train: images/train
val: images/val

# 类别数量
nc: 2

# 类别名称 (顺序必须与数据集标签一致)
names:
  0: occupied  # 占用
  1: empty     # 空闲
```

#### 2. Python 训练脚本

创建一个 `train.py` 文件，运行此代码即可开始训练。

```python
from ultralytics import YOLO

def main():
    # 1. 加载预训练模型
    # 'yolov11n.pt' 是 nano 版本，速度最快，适合部署。
    # 如果需要更高精度，可以换成 'yolov11s.pt', 'yolov11m.pt' 等
    model = YOLO('yolov11n.pt')

    # 2. 开始训练
    results = model.train(
        data='parking_data.yaml',  # 数据配置文件路径
        epochs=100,                # 训练轮次，建议 100-300
        imgsz=640,                 # 输入图像尺寸 (与数据集一致)
        batch=16,                  # 批次大小，根据显存调整
        name='parking_det_v1',     # 训练任务名称
        device=0,                  # 设备：0 代表 GPU，'cpu' 代表 CPU
        workers=8,                 # 数据加载线程数
        patience=50,               # 早停机制：如果 50 轮没有提升则停止
        project='runs/parking'     # 结果保存路径
    )

    print("训练完成！")

if __name__ == '__main__':
    main()
```

#### 3. 验证模型 (推理)

训练完成后，你可以使用以下代码测试模型效果：

```python
from ultralytics import YOLO

# 加载训练好的最佳权重
model = YOLO('runs/parking/parking_det_v1/weights/best.pt')

# 预测
# source 可以是图片路径、视频路径或 0 (摄像头)
results = model(source='test_parking.jpg', show=True, save=True)
```

### 💡 使用提示

- **路径修改**：请务必修改 `parking_data.yaml` 中的 `path` 为你的实际数据集路径。
- **数据划分**：根据你提供的数据，验证集和测试集数量较少（67 和 30 张）。如果训练过程中验证指标波动较大，建议适当增加验证集数量（例如从训练集中划拨一部分）。
- **显存设置**：如果训练时报错 `CUDA out of memory`，请减小 `batch` 参数（例如改为 4 或 8）。
- **类别平衡**：`occupied` 和 `empty` 的样本数量比较均衡（3913 vs 3199），这是一个很好的数据集特征，有助于模型学习。
