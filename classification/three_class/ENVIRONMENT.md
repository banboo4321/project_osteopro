# 本次训练环境

训练硬件：NVIDIA GeForce RTX 3080 Ti，12 GB 显存。

| 组件 | 实际版本 |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu124 |
| PyTorch CUDA runtime | 12.4 |
| NumPy | 2.1.3 |
| pandas | 2.3.3 |
| scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| matplotlib | 3.9.2 |
| openpyxl | 3.1.5 |

实际训练参数为 batch 8、累积 1、4 个数据读取进程、AMP，默认最多 80 epoch，早停 patience 15。优化器 AdamW，初始学习率 3e-4、weight decay 1e-4；验证损失驱动学习率降低，验证均衡准确率选择模型。

GPU 预检查的峰值 allocated 显存约 1227.7 MiB；该值为单批训练步骤的程序分配峰值，完整训练还包含 CUDA 缓存与读取进程开销。本地另使用 CPU 成功加载选定权重并对 CT 流程导出的三个原 HU 数组完成推理。

项目 requirements.txt 用于补充数据处理和评估依赖，不覆盖已有 CUDA PyTorch。训练环境和推理环境分别配置；分类推理所需的网络与输入变换均随源代码和模型说明提供。
