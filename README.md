# ExDark 低光汽车检测

本项目在 ExDark 上使用预训练 YOLOv8n，比较原图与 Gamma 提亮图的汽车检测结果。实验在验证集选择 Gamma 指数，在测试集比较误检、漏检及逐目标检出状态。

- [课程报告（PDF）](低光汽车检测课程设计报告.pdf) · [Word](低光汽车检测课程设计报告.docx) · [LaTeX 源码包](低光汽车检测-LaTeX源码.zip)
- [实验记录](课程设计方案与实验记录.md) · [指标表](results/metrics.csv) · [逐目标配对汇总](results/paired.json)
- 推理入口为 `experiment.py`，统计绘图入口为 `plot_results.py`。

## 运行实验

在 Python 环境中安装 PyTorch、Ultralytics、OpenCV、NumPy 和 Matplotlib。获取 [ExDark 数据及标注](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) 和 YOLOv8n 预训练权重。数据根目录中放置 `imageclasslist.txt`、图像目录 `ExDark/` 和标注目录 `ExDark_Annno/`。

```sh
python experiment.py --data "path/to/ExDark-root" --weights "path/to/yolov8n.pt" --output results_repeat
python plot_results.py results_repeat
```

GPU 环境可用 `--device 0`，CPU 环境可用 `--device cpu`。LaTeX 主文件位于 `paper/main.tex`，可在 `paper/` 下运行 `latexmk -xelatex main.tex`。
