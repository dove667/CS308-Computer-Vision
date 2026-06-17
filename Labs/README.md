# CS308 计算机视觉 Lab 导览

> 这门课的实验覆盖了从经典图像处理、传统 CV 到深度学习/大模型的完整演进路线。  
> 按 lab 序号读下去，基本就是 CV 领域的技术进化史。

---

## Lab 1 — 图像 I/O 基础
**文件:** `lab1_open_and_save_img.ipynb`

用 OpenCV 和 PIL 打开、显示、转换、保存图片。主角是经典 Lenna 图。对比了 BGR↔RGB 的色彩空间差异以及两种库的灰度转换结果差异。

---

## Lab 2 — 色彩空间与变换
**文件:** `lab2.ipynb`

手撸色彩空间转换器 — 用像素遍历逐点实现 BGR→RGB、BGR→HSV，不调库的 `cvtColor`。也介绍了 HSV、HLS、YCrCb、CMYK 等色彩空间的物理含义。

---

## Lab 3 — 图像处理：点算子与邻域算子
**文件:** `Lab3.ipynb`

- **Alpha 抠图合成** — 把 Lenna 抠到背景图上的 alpha blending
- **直方图** — 各通道直方图绘制 + 直方图均衡化增强对比度
- **线性邻域滤波** — 盒状模糊、高斯模糊、自定义卷积核、去噪
- **非线性邻域滤波** — 中值滤波（抗椒盐噪声）、双边滤波（保边平滑）

---

## Lab 4 — 频域滤波与图像融合
**文件:** `lab4.ipynb`

- **FFT/DFT** — 手写 DFT + NumPy FFT 对比，在频域用理想/高斯滤波器做低通/高通
- **频域去噪** — 加椒盐噪声 → 频域高斯滤波恢复
- **图像金字塔融合** — 经典 orapple 实验：将苹果和橘子分别做高斯/拉普拉斯金字塔，左半右半拼接后再重建
- **几何变换** — 手写图像旋转（带扩展画布选项）

---

## Lab 5 — 特征检测与描述
**文件:** `Lab 5.ipynb`

- **Hough 变换** — 从零实现霍夫直线检测（Canny → 累加器 → 峰值 → 画线）
- **Canny 边缘检测** — 调用 OpenCV 版本
- **Harris 角点检测** — `cornerHarris` 检测并标记红点
- **SIFT** — 尺度不变特征变换，检测关键点并可视化（4 阶段：尺度空间极值 → 关键点定位 → 方向分配 → 描述子）

---

## Lab 6 — 拟合技术
**文件:** `lab6.ipynb`

**最小二乘 (LS)** 与 **总体最小二乘 (TLS/SVD)** 的对比。在合成噪声数据上拟合直线，比较两种方法的优劣。

---

## Lab 7 — PCA 与降维
**文件:** `lab7.ipynb`

手把手 PCA：生成相关椭圆形数据 → 标准化 → sklearn PCA → 解释方差比 → 降维可视化。还介绍了 Isomap（流形学习/非线性降维）。

---

## Lab 8 — 聚类与 SVM
**文件:** `Lab 8.ipynb` + `svm_from_scratch.ipynb`

- **聚类**：K-Means（对比 k-means++ / 随机 / PCA 初始化）、Mean-Shift。在 digits 数据集上评估指标（同质性、完整性、V-measure、ARI、轮廓系数）
- **SVM**：从零实现支持向量机，可视化决策边界、最大间隔、支持向量

---

## Lab 9 — 神经网络与 MNIST 手写数字识别
**文件:** `Lab9.ipynb` + `demo/demo_09.ipynb`

PyTorch 搭建全连接 DNN，在 MNIST 上跑手写数字分类（~98.7% 训练 acc / ~98.2% 测试 acc）。大篇幅讲神经网络理论：感知机、激活函数、损失函数、优化器、反向传播、过拟合、正则化、Dropout、BN、注意力机制等。

附送的 demo 用 t-SNE 和 PCA 对 2D 合成数据做降维可视化。

---

## Lab 10 — CNN 基础与 Viola-Jones 人脸检测
**文件:** `CNN_basic.ipynb` + `FaceDetector.ipynb`

- **CNN 理论**：卷积核、池化、stride/padding、感受野、特征图。架构巡礼 LeNet → AlexNet → VGG → GoogLeNet → R-CNN → ResNet → DenseNet → YOLO → GAN → Transformer → ViT
- **Viola-Jones 人脸检测**：Haar-like 特征、积分图（O(1) 特征计算）、AdaBoost 特征选择、级联分类器。用了 INRIA Person 行人检测数据集

---

## Lab 11 — 实例分割（Mask R-CNN 微调）
**文件:** `torchvision_finetuning_instance_segmentation.ipynb`

加载 Penn-Fudan 行人数据集，定义一个自定义 Dataset 类，然后微调预训练的 **Mask R-CNN** 做行人实例分割。训练 + COCO 风格评估。仓库里还带了一整套 torchvision 源码供查阅。

---

## Lab 12 — 语义分割（Mini U-Net）
**文件:** `Lab12.ipynb`

逐块构建 Mini U-Net：Conv → 下采样（MaxPool） → 上采样（双线性插值） → 跳跃连接 → 空洞卷积 → ROI Align。在 Penn-Fudan 上训 30 个 epoch，~88% 训练 / ~87% 测试准确率。模型保存为 `fudanped_model.pth`。

---

## Lab 13 — 目标跟踪
**文件:** `ObjectTracking.ipynb`

两部分：
1. **特征提取器** — 支持 Color Histogram / HOG / ResNet18 CNN 三种特征，生成相似度热力图
2. **经典追踪管线** — 基于 HSV 颜色检测 → Kalman Filter 运动预测 → 贪心数据关联。输出 `classic_tracking_output.mp4`

---

## Lab 14 — 视频目标分割 (VOS)
**文件:** `VOS.ipynb`

半监督 / 交互式 / 无监督三种 VOS 范式介绍。实现了一个简化版 VOS tracker：CSRT/KCF 追踪器 + 颜色前景提取 + 形态学处理 + 帧间 mask 传播。处理 `input.mp4` 并输出 `output_tracked.mp4`。还附了 X-AnyLabeling + SAM2 的安装配置指南。

---

## Lab 15 — 视觉语言模型 + CV 计算
**文件:** `Lab15.ipynb` + `Calculation_in_CV.ipynb`

**VL 模型部分：**
- **BLIP** — 加载本地 BLIP 模型，生成图片描述（"a woman sitting on the beach with her dog"）
- **CLIP** — 加载 RN50 权重，做零样本图文匹配（"a photo of a cat" 匹配 cat.jpg 得到 73.6%）

**CV 计算部分：**
- 手写 NumPy 卷积（conv2d 支持 padding/stride）
- AlexNet 逐层参数量计算（约 62M）

---

## 路线概览

| Lab | 主题 | 领域 |
|-----|------|------|
| 1 | 图像 I/O 入门 | 传统图像处理 |
| 2 | 色彩空间与变换 | 传统图像处理 |
| 3 | 点算子 & 邻域滤波 | 传统图像处理 |
| 4 | 频域滤波 & 金字塔融合 | 传统图像处理 |
| 5 | 特征检测 (Hough, Harris, SIFT) | 传统 CV 特征 |
| 6 | 最小二乘 & TLS 拟合 | 数学方法 |
| 7 | PCA & 降维 | 数学方法 |
| 8 | 聚类 & SVM | 传统 ML |
| 9 | 神经网络 & MNIST | 深度学习入门 |
| 10 | CNN 基础 & Viola-Jones 人脸检测 | 深度学习 + 传统 CV |
| 11 | Mask R-CNN 实例分割 | 深度学习 |
| 12 | Mini U-Net 语义分割 | 深度学习 |
| 13 | 目标跟踪 (Kalman Filter) | 传统跟踪 |
| 14 | 视频目标分割 (VOS) | 视频理解 |
| 15 | BLIP/CLIP 多模态 & AlexNet 参数量计算 | 多模态大模型 |

**一句话总结：** 从像素操作一路走到多模态大模型，1→4 是经典图像处理，5→8 是传统特征/ML，9→12 是深度学习上台阶，13→15 是视频和多模态前沿。
