###############################################################################
# Code from
# https://github.com/pytorch/vision/blob/master/torchvision/datasets/folder.py
# Modified the original code so that it also loads images from the current
# directory as well as the subdirectories
###############################################################################

import os
import os.path

try:
    import h5py
except ModuleNotFoundError:
    h5py = None

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]


def read_fns(filename):
    with open(filename) as f:
        fns = f.readlines()
        fns = [fn.strip() for fn in fns]
    return fns


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, fns=None):
    """
    从给定目录中收集图像文件的路径并返回列表。
    Args:
    - dir (str): 包含图像文件的目录路径。
    - fns (list, optional): 图像文件名列表。如果提供，则仅收集此列表中的图像文件。默认为None。
    Returns:
    - images (list): 包含图像文件路径的列表。
    """
    images = []
    if dir.endswith(".h5"):
        if h5py is None:
            raise ModuleNotFoundError(
                "h5py is required to load datasets from .h5 files. "
                "Please `pip install h5py` or use a directory dataset instead.")
        with h5py.File(dir, 'r') as h5f:
            images = sorted(h5f.keys())
    else:
        assert os.path.isdir(dir), '%s is not a valid directory' % dir

        if fns is None:
            for root, _, fnames in sorted(os.walk(dir)):
                for fname in fnames:
                    if is_image_file(fname):                
                        path = os.path.join(root, fname)
                        images.append(path)
        else:
            for fname in fns:
                if is_image_file(fname):
                    path = os.path.join(dir, fname)
                    images.append(path)
    return images
