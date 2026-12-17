"""在本机 PyTorch CUDA 环境中复用 wcs 环境的 Ultralytics 包。"""
import sys

from experiment import main

sys.path.append(r"F:\Anaconda3\envs\wcs\Lib\site-packages")

if __name__ == "__main__":
    main()
