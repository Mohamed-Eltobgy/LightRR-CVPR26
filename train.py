import os
import sys
from os.path import join

import torch.backends.cuda
import torch.backends.cudnn as cudnn

project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)
sys.path.insert(0, project_root)

import util.util as util
from data.image_folder import read_fns
from engine import Engine
from options.net_options.train_options import TrainOptions


def _resolve_data_root(opt):
    if getattr(opt, 'data_root', None):
        return opt.data_root

    candidates = [
        os.path.join('.', 'datasets_link', 'reflection-removal'),
        getattr(opt, 'base_dir', None),
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return candidates[0]


def _set_learning_rate(engine, lr):
    for optimizer in engine.model.optimizers:
        print('[i] set learning rate to {}'.format(lr))
        util.set_opt_param(optimizer, 'lr', lr)


def _build_dual_train_loader(opt, datadir):
    import data.sirs_dataset_dual as datasets

    datadir_syn = join(datadir, 'train/VOCdevkit/VOC2012/PNGImages')
    datadir_real = join(datadir, 'train/real')
    datadir_nature = join(datadir, 'train/nature')

    syn_set = opt.SynTrain_set.lower()
    if syn_set == "1k":
        fns = read_fns(join(datadir, 'train/VOCdevkit/top1k_VOC2012_224_train_png.txt'))
        train_dataset = datasets.DSRDataset(datadir_syn, fns, size=opt.max_dataset_size, enable_transforms=True)
    elif syn_set == "all":
        fns = read_fns(join(datadir, 'train/VOCdevkit/VOC2012_224_train_png.txt'))
        train_dataset = datasets.DSRDataset(datadir_syn, fns, size=opt.max_dataset_size, enable_transforms=True)
    elif opt.SynTrain_set.isdigit():
        train_dataset = datasets.DSRDataset(datadir_syn, size=int(opt.SynTrain_set), enable_transforms=True)
    else:
        raise ValueError(f"Unsupported --SynTrain_set: {opt.SynTrain_set}")

    if opt.preset == 'S':
        if opt.SynTrain_set.isdigit():
            train_dataset_fusion = datasets.FusionDataset([train_dataset], [1])
        else:
            train_dataset_real = datasets.DSRTestDataset(datadir_real, enable_transforms=True, if_align=opt.if_align)
            train_dataset_fusion = datasets.FusionDataset([train_dataset, train_dataset_real], [0.7, 0.3], size=9999)
    else:
        if opt.SynTrain_set.isdigit():
            train_dataset_fusion = datasets.FusionDataset([train_dataset], [1])
        else:
            train_dataset_real = datasets.DSRTestDataset(datadir_real, enable_transforms=True, if_align=opt.if_align)
            train_dataset_nature = datasets.DSRTestDataset(datadir_nature, enable_transforms=True, if_align=opt.if_align)
            train_dataset_fusion = datasets.FusionDataset(
                [train_dataset, train_dataset_real, train_dataset_nature],
                [0.6, 0.2, 0.2],
                size=9999)

    train_loader = datasets.DataLoader(
        train_dataset_fusion,
        batch_size=opt.batchSize,
        shuffle=True,
        num_workers=opt.nThreads,
        pin_memory=True,
        drop_last=True)
    return train_loader


def _build_dual_eval_loaders(opt, datadir):
    import data.sirs_dataset_dual as datasets

    eval_dataset_solidobject = datasets.DSRTestDataset(
        join(datadir, 'test/SIR2/SolidObjectDataset'), size=opt.val_size, if_align=opt.if_align)
    eval_dataset_postcard = datasets.DSRTestDataset(
        join(datadir, 'test/SIR2/PostcardDataset'), size=opt.val_size, if_align=opt.if_align)
    eval_dataset_wild = datasets.DSRTestDataset(
        join(datadir, 'test/SIR2/WildSceneDataset'), size=opt.val_size, if_align=opt.if_align)
    eval_dataset_real = datasets.DSRTestDataset(
        join(datadir, 'test/real20_420'), size=opt.val_size, if_align=opt.if_align)
    eval_dataset_nature = datasets.DSRTestDataset(
        join(datadir, 'test/Nature'), size=opt.val_size, if_align=opt.if_align)

    eval_dataloader_solidobject = datasets.DataLoader(
        eval_dataset_solidobject, batch_size=1, shuffle=False, num_workers=opt.nThreads, pin_memory=True)
    eval_dataloader_postcard = datasets.DataLoader(
        eval_dataset_postcard, batch_size=1, shuffle=False, num_workers=opt.nThreads, pin_memory=True)
    eval_dataloader_wild = datasets.DataLoader(
        eval_dataset_wild, batch_size=1, shuffle=False, num_workers=opt.nThreads, pin_memory=True)
    eval_dataloader_real = datasets.DataLoader(
        eval_dataset_real, batch_size=1, shuffle=False, num_workers=opt.nThreads, pin_memory=True)
    eval_dataloader_nature = datasets.DataLoader(
        eval_dataset_nature, batch_size=1, shuffle=False, num_workers=opt.nThreads, pin_memory=True)

    return {
        'real': eval_dataloader_real,
        'solidobject': eval_dataloader_solidobject,
        'postcard': eval_dataloader_postcard,
        'wild': eval_dataloader_wild,
        'nature': eval_dataloader_nature,
    }


def main():
    opt = TrainOptions().parse()

    # Normalize preset naming (keep historical default behavior of old train.py)
    if not getattr(opt, 'preset', None):
        opt.preset = 'L'

    print(opt)
    cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if opt.debug:
        opt.nEpochs = 40
        opt.max_dataset_size = 9999
        opt.no_log = False
        opt.nThreads = 14
        if opt.SynTrain_set == 'all':
            opt.SynTrain_set = '32'

    datadir = _resolve_data_root(opt)

    if opt.preset in {'S', 'L'}:
        train_loader = _build_dual_train_loader(opt, datadir)
        eval_loaders = _build_dual_eval_loaders(opt, datadir)
    else:
        raise ValueError(f"Unsupported --preset: {opt.preset}")

    engine = Engine(opt)
    result_dir = os.path.join(opt.savedir, 'results')

    if opt.resume or opt.debug_eval:
        save_dir = os.path.join(result_dir, '%03d' % engine.epoch)
        os.makedirs(save_dir, exist_ok=True)
        engine.save_model()
    else:
        _set_learning_rate(engine, opt.lr)

    while engine.epoch <= opt.nEpochs:
        if engine.epoch >= 20:
            engine.model.opt.lambda_gan = 0.01  # gan loss is added after epoch

        print('random_seed: ', opt.seed)
        engine.train(train_loader)

        if engine.epoch % 1 == 0 or engine.epoch == opt.nEpochs:
            save_dir = os.path.join(result_dir, '%03d' % engine.epoch)
            os.makedirs(save_dir, exist_ok=True)

            if opt.short_eval:
                engine.eval(eval_loaders['nature'], dataset_name='testdata_nature20', savedir=save_dir, suffix='nature20')
            else:
                engine.eval(eval_loaders['real'], dataset_name='testdata_real20', savedir=save_dir, suffix='real20')
                engine.eval(eval_loaders['solidobject'], dataset_name='testdata_solidobject', savedir=save_dir, suffix='solidobject')
                engine.eval(eval_loaders['postcard'], dataset_name='testdata_postcard', savedir=save_dir, suffix='postcard')
                engine.eval(eval_loaders['wild'], dataset_name='testdata_wild', savedir=save_dir, suffix='wild')


if __name__ == '__main__':
    main()
