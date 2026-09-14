import os
import sys
from os.path import join

import torch.backends.cudnn as cudnn

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, project_root)

import data.sirs_dataset_dual as datasets
from data.image_folder import read_fns
from engine import Engine
from options.net_options.train_options import TrainOptions
from tools import mutils

opt = TrainOptions().parse()

opt.isTrain = False
cudnn.benchmark = True
opt.no_log = True
opt.verbose = False

data_root = opt.data_root or "./datasets_link/reflection-removal"
if not os.path.isdir(data_root) and getattr(opt, 'base_dir', None) and os.path.isdir(opt.base_dir):
    data_root = opt.base_dir
test_dir = join(data_root, 'test', 'real20_420')
test_dataset_real = datasets.DSRTestDataset(test_dir, fns=read_fns('data/real_test.txt'), if_align=opt.if_align)

test_dataloader_real = datasets.DataLoader(test_dataset_real, 
                                           batch_size=1, 
                                           shuffle=False, 
                                           num_workers=opt.nThreads,
                                           pin_memory=True)

engine = Engine(opt)

"""Main Loop"""
result_dir = os.path.join('./checkpoints', opt.name, mutils.get_formatted_time())

res = engine.test(test_dataloader_real, savedir=join(result_dir, 'test'))
