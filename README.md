# 🐱🐶 Cat-Dog-Classification: 基于 GoogLeNet 的猫狗图像分类系统

> 本项目利用深度学习技术，通过完全手写的 **GoogLeNet (Inception v1)** 模型，实现对猫和狗图像的高精度二分类识别。项目不仅包含了完整的训练与推理流程，还引入了 **Grad-CAM** 热力图技术来可视化模型的决策区域。

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📑 项目架构与文件说明

项目代码结构清晰，涵盖了从数据清洗、特征提取到模型推理的全流程：

* **`model.py`**: 核心算法文件。从零构建了 `Inception` 模块及 `GoogLeNet` 网络，并内置了 Kaiming 权重初始化。
* **`data_partitioning.py`**: 数据预处理工具。负责将 `data_cat_dog` 原始数据集按 **9:1** 的比例自动划分为 `train` (训练集) 与 `test` (测试集)。
* **`mean_std.py`**: 像素特征分析脚本。计算全数据集的均值 (Mean) 与标准差 (Std)，用于后续的标准化预处理。
* **`train_model.py`**: 模型训练引擎。包含数据加载、Adam 优化器配置、交叉熵损失计算，并通过 Matplotlib 绘制训练准确率与 Loss 曲线。
* **`test_model.py`**: 推理评估脚本。加载 `best_model.pth` 对单张图像（如 `1-140305131415.jpg`）进行预测，包含反归一化与中文字体显示逻辑。
* **`cam_test.py`**: 可解释性分析脚本。利用 Grad-CAM 算法生成类激活热力图，直观展示模型在分类时“看”到了图像的哪个部分。

---

## 🚀 算法核心细节


### 1. 模型实现
模型采用经典的并行卷积结构（Inception），同时提取图像的多尺度特征：
* **输入尺寸**: 224 x 224 (RGB)
* **分类输出**: 2 类 (猫、狗)
* **特征提取**: 通过 1x1, 3x3, 5x5 卷积核并行运算获取丰富的局部细节。

### 2. 标准化参数 (Normalization)
根据 `mean_std.py` 的全量像素统计，本项目在 `train_model.py` 和 `test_model.py` 中使用了以下特定的归一化参数：
* **Mean**: `[0.162, 0.151, 0.138]`
* **Std**: `[0.058, 0.052, 0.048]`

---

## 🛠 使用步骤

### 第一步：准备数据
将原始的猫狗图片放入 `data_cat_dog` 目录，然后运行划分脚本生成按类别归置的 `data` 文件夹：
```bash
python data_partitioning.py
```

### 第二步：模型训练
启动训练程序，系统会自动保存验证集表现最优的权重文件，并在结束后弹出 Loss 与 Acc 曲线图：
```bash
python train_model.py
```

### 第三步：模型单张推理
将待识别的图片放在根目录（需在代码中修改对应图片名），运行预测脚本查看结果（支持弹窗显示原图与中文预测标签）：
```bash
python test_model.py
```

### 第四步：Grad-CAM 热力图可视化 (可选)
运行此脚本，查看模型对特定图像（支持切换 ResNet50 或自定义 GoogLeNet）的注意力热力图：
```bash
python cam_test.py
```


---

## ⚠️ 注意点
> * **权重保存路径**: `train_model.py` 中默认的权重保存路径为绝对路径 `C:/Users/jiang/Desktop/dog-cat/best_model.pth`，如果在其他设备运行，请修改为相对路径 `./best_model.pth` 避免报错。
> * **中文字体问题**: `test_model.py` 绘图时默认使用 `SimHei` 字体。如果是 Mac 或 Linux 系统，请更改为系统中支持的中文字体。
> * **显卡支持**: 代码默认优先使用 **CUDA** 进行加速，若无 GPU 环境则自动无缝切换至 CPU。

---

## 📦 环境依赖
除了常规的深度学习库，运行 Grad-CAM 还需要额外的依赖：
* `torch >= 1.7.0`
* python==3.8
* pytorch==1.10.1
* Cudatookit==11.3
* Cudnn==8.2
* torchsummary==1.5.1
* numpy==1.23.2
* pandas==3.5.0
* sklearn==0.0
* `grad-cam` (用于 `cam_test.py`: `pip install grad-cam`)
