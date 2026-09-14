import os
import sys
from os.path import join

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, project_root)

import torch.backends.cuda
import torch.backends.cudnn as cudnn

import data.sirs_dataset_dual as datasets
import util.util as util
from data.image_folder import read_fns
from engine import Engine
from options.net_options.train_options import TrainOptions

opt = TrainOptions().parse()
print(opt)
cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True

################################
# 这个文件是用来进行对单张图片的过拟合验证的
################################



if opt.debug:
    opt.nEpochs = 40
    opt.max_dataset_size = 9999
    opt.no_log = False
    opt.nThreads = 0
    opt.serial_batches = True
    opt.SynTrain_set = '1k'

opt.val_size = 10

datadir = os.path.join('./datasets_link/reflection-removal')

datadir_syn = join(datadir, 'train/VOCdevkit/VOC2012/PNGImages')
train_dataset = datasets.DSRDataset(
    datadir_syn, read_fns(os.path.join(datadir, 'train/VOCdevkit/top16_VOC2012_224_train_png.txt')), size=opt.max_dataset_size, enable_transforms=True, repeat=4)

train_dataset_fusion = datasets.FusionDataset([train_dataset])
train_dataloader_fusion = datasets.DataLoader(
    train_dataset_fusion, batch_size=opt.batchSize, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

# eval_dataset_postcard = datasets.DSRTestDataset(join(datadir, 'test/SIR2/PostcardDataset'), size=1, if_align=opt.if_align)

# eval_dataset = datasets.DSRDataset(
#     datadir_syn, read_fns(os.path.join(datadir, 'train/VOCdevkit/top10_VOC2012_224_train_png.txt')),
#     size=opt.max_dataset_size, enable_transforms=True)
eval_dataset = datasets.DSRDataset(
    datadir_syn, read_fns(os.path.join(datadir, 'train/VOCdevkit/top16_VOC2012_224_train_png.txt')), size=opt.max_dataset_size, enable_transforms=True)
eval_dataloader_postcard = datasets.DataLoader(eval_dataset, batch_size=1, shuffle=False,
    num_workers=opt.nThreads, pin_memory=True)

"""Main Loop"""
engine = Engine(opt)
# result_dir = os.path.join(f'checkpoints/{opt.name}/results', mutils.get_formatted_time())

result_dir = os.path.join(opt.savedir, 'results')
                          

def set_learning_rate(lr):
    for optimizer in engine.model.optimizers:
        print('[i] set learning rate to {}'.format(lr))
        util.set_opt_param(optimizer, 'lr', lr)


if opt.resume or opt.debug_eval:
    save_dir = os.path.join(result_dir, '%03d' % engine.epoch)
    os.makedirs(save_dir, exist_ok=True)
    engine.save_model()

    # engine.eval(train_dataloader_fusion, dataset_name='testdata_postcard', savedir=save_dir, suffix='postcard')
    
# define training strategy
engine.model.opt.lambda_gan = 0
# engine.model.opt.lambda_gan = 0.01
set_learning_rate(opt.lr)

while engine.epoch < opt.nEpochs:
    if engine.epoch >= 20:
        engine.model.opt.lambda_gan = 0.01  # gan loss is added after epoch

    # print('random_seed: ', opt.seed)
    engine.train(train_dataloader_fusion)

    if engine.epoch % 1 == 0:
        save_dir = os.path.join(result_dir, '%03d' % engine.epoch)
        os.makedirs(save_dir, exist_ok=True)
        engine.eval(eval_dataloader_postcard, dataset_name='datadir_syn', savedir=save_dir, suffix='datadir_syn')
