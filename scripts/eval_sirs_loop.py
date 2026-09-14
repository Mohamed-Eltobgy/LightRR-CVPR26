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
import util.util as util

opt = TrainOptions().parse()

cudnn.benchmark = True








opt.resume = True
opt.dataset = 'sirs_dataset'

data_root = opt.data_root or "./datasets_link/reflection-removal"
if not os.path.isdir(data_root) and getattr(opt, 'base_dir', None) and os.path.isdir(opt.base_dir):
    data_root = opt.base_dir
opt.base_dir = data_root
opt.isTrain = False
opt.verbose = False
datadir = os.path.join(opt.base_dir, 'test')

# Define evaluation/test dataset
eval_dataset_real = datasets.DSRTestDataset(join(datadir, f'real20_420'),
                                             fns=read_fns('data/real_test.txt'),
                                             if_align=opt.if_align)
eval_dataset_postcard = datasets.DSRTestDataset(join(datadir, 'SIR2/PostcardDataset'),
                                                 if_align=opt.if_align)
eval_dataset_solidobject = datasets.DSRTestDataset(join(datadir, 'SIR2/SolidObjectDataset'),
                                                    if_align=opt.if_align)
eval_dataset_wild = datasets.DSRTestDataset(join(datadir, 'SIR2/WildSceneDataset'),
                                             if_align=opt.if_align)

# eval_dataset_nature = datasets.DSRTestDataset(join(datadir, 'Nature'), if_align=opt.if_align)

eval_dataloader_real = datasets.DataLoader(
    eval_dataset_real, batch_size=1, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

eval_dataloader_solidobject = datasets.DataLoader(
    eval_dataset_solidobject, batch_size=1, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

eval_dataloader_postcard = datasets.DataLoader(
    eval_dataset_postcard, batch_size=1, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

eval_dataloader_wild = datasets.DataLoader(
    eval_dataset_wild, batch_size=1, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

# eval_dataloader_nature = datasets.DataLoader(
#     eval_dataset_nature, batch_size=1, shuffle=False,
#     num_workers=opt.nThreads, pin_memory=True)
weight_dir = opt.weight_dir
if not weight_dir:
    raise ValueError('Please pass --weight_dir <dir containing checkpoints>.')

weight_paths = sorted(os.listdir(weight_dir))
root = os.path.dirname(weight_dir)
result_dir = os.path.join(root, 'results')
os.makedirs(result_dir, exist_ok=True)
logger = util.get_logger(os.path.join(root, 'logs', 'log_test'))

for weight_path in weight_paths:
    opt.weight_path = os.path.join(weight_dir, weight_path)
    engine = Engine(opt)
    epoch_result_dir = os.path.join(result_dir, str(engine.epoch))
    if os.path.exists(epoch_result_dir):
        continue
    
    os.makedirs(epoch_result_dir)
    """Main Loop"""
    res = engine.eval(eval_dataloader_real, dataset_name='testdata_real',
                    savedir=join(epoch_result_dir, 'real20'), loss_key=None, suffix='real20')
    # print(res)
    logger.info('Epoch: %d, %s, %s' % (engine.epoch, 'testdata_real'[:10].ljust(10), str(res)))

    res = engine.eval(eval_dataloader_solidobject, dataset_name='testdata_solidobject',
                    savedir=join(epoch_result_dir, 'solidobject'), loss_key=None, suffix='solidobject')
    # print(res)
    logger.info('Epoch: %d, %s, %s' % (engine.epoch, 'testdata_solidobject'[:10].ljust(10), str(res)))
    
    res = engine.eval(eval_dataloader_postcard, dataset_name='testdata_postcard',
                    savedir=join(epoch_result_dir, 'postcard'), loss_key=None, suffix='postcard')
    # print(res)
    logger.info('Epoch: %d, %s, %s' % (engine.epoch, 'testdata_postcard'[:10].ljust(10), str(res)))
    
    res = engine.eval(eval_dataloader_wild, dataset_name='testdata_wild',
                    savedir=join(epoch_result_dir, 'wild'), loss_key=None, suffix='wild')
    # print(res)
    logger.info('Epoch: %d, %s, %s' % (engine.epoch, 'testdata_wild'[:10].ljust(10), str(res)))
    
    logger.info('Epoch: %d, %s, %s' % (engine.epoch, 'Avg'.ljust(10), str(engine.all_average)))
