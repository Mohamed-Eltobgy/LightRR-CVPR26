import math
import os.path
import random
from os.path import join
import re

import cv2
import numpy as np
import torch.utils.data
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.signal import convolve2d

import sys
sys.path.append("./")
from data.image_folder import make_dataset
from data.torchdata import Dataset as BaseDataset
from scipy.stats import truncnorm


def natural_sort_key(s):
    """
    为自然排序生成排序键。
    将字符串分割为数字部分和非数字部分，
    数字部分转换为整数，非数字部分保持不变。
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


def __scale_width(img, target_width):
    ow, oh = img.size
    if (ow == target_width):
        return img
    w = target_width
    h = int(target_width * oh / ow)
    h = math.ceil(h / 2.) * 2  # round up to even
    return img.resize((w, h), Image.BICUBIC)


def __scale_height(img, target_height):
    ow, oh = img.size
    if (oh == target_height):
        return img
    h = target_height
    w = int(target_height * ow / oh)
    w = math.ceil(w / 2.) * 2
    return img.resize((w, h), Image.BICUBIC)


def paired_data_transforms(img_1, img_2, unaligned_transforms=False):
    """
    用于对一对图像进行数据增强和预处理操作，常用于训练图像对相关的模型，比如用于图像配对的模型或者类似对抗生成网络中的配对图像训练。
    """
    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    target_size = int(random.randint(224, 448) / 2.) * 2    # 确定一个随机的目标尺寸 target_size，范围在 224 到 448 之间的偶数。
    ow, oh = img_1.size
    if ow >= oh:
        img_1 = __scale_height(img_1, target_size)
        img_2 = __scale_height(img_2, target_size)
    else:
        img_1 = __scale_width(img_1, target_size)
        img_2 = __scale_width(img_2, target_size)

    if random.random() < 0.5:   # 水平翻转（Horizontal Flip）操作
        img_1 = TF.hflip(img_1)
        img_2 = TF.hflip(img_2)

    if random.random() < 0.5:
        angle = random.choice([90, 180, 270])
        img_1 = TF.rotate(img_1, angle)
        img_2 = TF.rotate(img_2, angle)

    i, j, h, w = get_params(img_1, (224, 224))  # 在两幅图像上进行裁剪，以获得尺寸为 (224, 224) 的区域。裁剪区域的位置是随机选择的。
    img_1 = TF.crop(img_1, i, j, h, w)

    if unaligned_transforms:    # 如果设置了 unaligned_transforms 为 True，则会在一幅图像上进行额外的随机平移变换，以使得两幅图像不完全对齐。
        # print('random shift')
        i_shift = random.randint(-10, 10)
        j_shift = random.randint(-10, 10)
        i += i_shift
        j += j_shift

    img_2 = TF.crop(img_2, i, j, h, w)

    return img_1, img_2


def triplet_data_transforms(img_1, img_2, img_3, unaligned_transforms=False):
    """
    用于对一组三个图像进行数据增强和预处理操作。
    """
    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    target_size = int(random.randint(224, 448) / 2.) * 2
    
    ow, oh = img_1.size
    if ow >= oh:
        img_1 = __scale_height(img_1, target_size)
        img_2 = __scale_height(img_2, target_size)
        img_3 = __scale_height(img_3, target_size)
    else:
        img_1 = __scale_width(img_1, target_size)
        img_2 = __scale_width(img_2, target_size)
        img_3 = __scale_width(img_3, target_size)

    # 水平翻转（Horizontal Flip）操作
    if random.random() < 0.5:
        img_1 = TF.hflip(img_1)
        img_2 = TF.hflip(img_2)
        img_3 = TF.hflip(img_3)

    # 旋转操作
    if random.random() < 0.5:
        angle = random.choice([90, 180, 270])
        img_1 = TF.rotate(img_1, angle)
        img_2 = TF.rotate(img_2, angle)
        img_3 = TF.rotate(img_3, angle)

    i, j, h, w = get_params(img_1, (224, 224))
    img_1 = TF.crop(img_1, i, j, h, w)

    if unaligned_transforms:
        i_shift = random.randint(-10, 10)
        j_shift = random.randint(-10, 10)
        i += i_shift
        j += j_shift

    img_2 = TF.crop(img_2, i, j, h, w)
    img_3 = TF.crop(img_3, i, j, h, w)

    return img_1, img_2, img_3


class ReflectionSynthesis_RDNet(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.
        R_ = np.asarray(R_, np.float32) / 255.

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode='same')

        a1 = truncnorm((0.82 - 1.109) / 0.118, (1.42 - 1.109) / 0.118, loc=1.109, scale=0.118)
        a2 = truncnorm((0.85 - 1.106) / 0.115, (1.35 - 1.106) / 0.115, loc=1.106, scale=0.115)
        a3 = truncnorm((0.85 - 1.078) / 0.116, (1.31 - 1.078) / 0.116, loc=1.078, scale=0.116)
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        
        y1, y2, y3 = a1.rvs(), a2.rvs(), a3.rvs()
        T_[..., 0] *= y1  
        T_[..., 1] *= y2  
        T_[..., 2] *= y3  
        T, R = T_, b * R_
        
        if random.random() < 0.7:
            I = T + R - T * R
        else:
            I = T + R
            if np.max(I) > 1:
                m = I[I > 1]
                m = (np.mean(m) - 1) * 1.3
                I = np.clip(T + np.clip(R - m, 0, 1), 0, 1)
        return T_, R_, I, (y1+y2+y3)/3, b


class DataLoader(torch.utils.data.DataLoader):
    def __init__(self, dataset, batch_size, shuffle, *args, **kwargs):
        super(DataLoader, self).__init__(dataset, batch_size, shuffle, *args, **kwargs)
        self.shuffle = shuffle

    def reset(self):
        if self.shuffle:
            print('Reset Dataset...')
            self.dataset.reset()


class DSRDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, enable_transforms=True, repeat=1):
        super(DSRDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.enable_transforms = enable_transforms
        self.repeat = repeat
        sortkey = lambda key: os.path.split(key)[-1]
        self.paths = sorted(make_dataset(datadir, fns), key=sortkey)
        if size is not None:
            if size >= len(self.paths):
                size == len(self.paths)
            self.paths = np.random.choice(self.paths, size)

        self.syn_model = ReflectionSynthesis_RDNet()
        self.reset(shuffle=False)

    def reset(self, shuffle=True):
        """
        前一半做B，后一半做R
        """
        if shuffle:
            random.shuffle(self.paths)
        num_paths = len(self.paths) // 2
        self.B_paths = self.paths[0:num_paths]
        self.R_paths = self.paths[num_paths:2 * num_paths]

    def data_synthesis(self, t_img, r_img):
        if self.enable_transforms:
            t_img, r_img = paired_data_transforms(t_img, r_img)

        t_img, r_img, m_img, a, b = self.syn_model(t_img, r_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)
        a = torch.tensor(a, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)

        return B, R, M, a, b

    def __getitem__(self, index):
        index_B = index % len(self.B_paths)
        index_R = index % len(self.R_paths)

        B_path = self.B_paths[index_B]
        R_path = self.R_paths[index_R]

        t_img = Image.open(B_path).convert('RGB')
        r_img = Image.open(R_path).convert('RGB')

        B, R, M, a, b = self.data_synthesis(t_img, r_img)
        fn = os.path.basename(B_path)
        return {'input': M, 'target_t': B, 'target_r': R, 'fn': fn, 'real': False, 'scalar_a':a, 'scalar_b':b}

    def __len__(self):
        if self.size is not None:
            return min(max(len(self.B_paths), len(self.R_paths)), self.size) * self.repeat
        else:
            return max(len(self.B_paths), len(self.R_paths)) * self.repeat


class DSRTestDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, enable_transforms=False, unaligned_transforms=False,
                 round_factor=1, flag=None, if_align=False):
        super(DSRTestDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = sorted(fns or os.listdir(join(datadir, 'blended')), key=natural_sort_key)
        self.enable_transforms = enable_transforms
        self.unaligned_transforms = unaligned_transforms
        self.round_factor = round_factor
        self.flag = flag
        self.if_align = if_align

        if size is not None:
            if size >= len(self.fns):
                size = len(self.fns)
            self.fns = self.fns[:size]
        # if size is not None:
        #     self.fns = self.fns[::max(len(self.fns)//size, 1)]
        # print("self.fns", len(self.fns))

    def align(self, x1, x2):
        h, w = x1.height, x1.width
        h, w = h // 32 * 32, w // 32 * 32
        x1 = x1.resize((w, h))
        x2 = x2.resize((w, h))
        return x1, x2

    def __getitem__(self, index):
        fn = self.fns[index]
        
        m_img = Image.open(join(self.datadir, 'blended', fn)).convert('RGB')
        t_img = Image.open(join(self.datadir, 'transmission_layer', fn)).convert('RGB')
        R = None
        if not os.path.exists(join(self.datadir, 'reflection_layer', fn)):
            if self.if_align:
                t_img, m_img = self.align(t_img, m_img)

            if self.enable_transforms:
                t_img, m_img = paired_data_transforms(t_img, m_img, self.unaligned_transforms)

            B = TF.to_tensor(t_img)
            M = TF.to_tensor(m_img)
            R = M - B
        else:
            r_img = Image.open(join(self.datadir, 'reflection_layer', fn)).convert('RGB')
            if self.if_align:
                t_img, m_img = self.align(t_img, m_img)
                t_img, r_img = self.align(t_img, r_img)
            
            if self.enable_transforms:
                t_img, m_img, r_img = triplet_data_transforms(t_img, m_img, r_img, self.unaligned_transforms)
            
            B = TF.to_tensor(t_img)
            M = TF.to_tensor(m_img)
            R = TF.to_tensor(r_img)

        dic = {'input': M, 'target_t': B, 'fn': fn, 'real': True, 'target_r': R, 
               'scalar_a': torch.tensor(1.0, dtype=torch.float32), 'scalar_b': torch.tensor(1.0, dtype=torch.float32)}
        
        if self.flag is not None:
            dic.update(self.flag)
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class FusionDataset(BaseDataset):
    def __init__(self, datasets, fusion_ratios=None, size=None):
        self.datasets = datasets
        self.size = size or sum([len(dataset) for dataset in datasets])
        self.fusion_ratios = fusion_ratios or [1. / len(datasets)] * len(datasets)
        print('[i] using a fusion dataset: %d %s imgs fused with ratio %s' % (
            self.size, [len(dataset) for dataset in datasets], self.fusion_ratios))

    def reset(self):
        for dataset in self.datasets:
            dataset.reset()

    def __getitem__(self, index):
        residual = 1
        for i, ratio in enumerate(self.fusion_ratios):
            if random.random() < ratio / residual or i == len(self.fusion_ratios) - 1:
                dataset = self.datasets[i]
                return dataset[index % len(dataset)]
            residual -= ratio

    def __len__(self):
        return self.size
