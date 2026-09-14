import torch
import torch.nn
import os
import numpy as np
from collections import OrderedDict

import models
import util.util as util
import util.index as index
from util.index import meanPSNR
import models.networks as networks
from models import arch

from util.util import tensor2im
from .base_model import BaseModel
from PIL import Image
from os.path import join
import torch.nn.functional as F
from models.arch.torch_wavelets import DWT_2D, IDWT_2D


class LightRRTrainingBase(BaseModel):
    """Training/evaluation wrapper for the paper's LightRR model."""
    def _init_optimizer(self, optimizers):
        self.optimizers = optimizers
        for optimizer in self.optimizers:
            util.set_opt_param(optimizer, 'initial_lr', self.opt.lr)
            util.set_opt_param(optimizer, 'weight_decay', self.opt.wd)

    def set_input(self, data, mode='train'):
        target_t = None
        target_r = None
        data_name = None
        mode = mode.lower()
        
        if mode == 'train':
            input, target_t, target_r = data['input'], data['target_t'], data['target_r']
            scalar_a, scalar_b = data['scalar_a'], data['scalar_b']
        elif mode == 'eval':
            input, target_t, target_r, data_name = data['input'], data['target_t'], data['target_r'], data['fn']
            scalar_a, scalar_b = data['scalar_a'], data['scalar_b']
        elif mode == 'test':
            input, data_name = data['input'], data['fn']
        else:
            raise NotImplementedError('Mode [%s] is not implemented' % mode)

        if len(self.gpu_ids) > 0:  # transfer data into gpu
            input = input.to(device=self.device)
            if target_t is not None:
                target_t = target_t.to(device=self.device)
            if target_r is not None:
                target_r = target_r.to(device=self.device)
            if scalar_a is not None:
                scalar_a = scalar_a.view(scalar_a.size(0), 1, 1, 1).to(device=self.device)
            else:
                scalar_a = torch.ones(input.size(0), 1, 1, 1, device=self.device)
            if scalar_b is not None:
                scalar_b = scalar_b.view(scalar_b.size(0), 1, 1, 1).to(device=self.device)
            else:
                scalar_b = torch.ones(input.size(0), 1, 1, 1, device=self.device)
            
        self.scalar_a = scalar_a.float()
        self.scalar_b = scalar_b.float()
        
        self.input = input.float()
        self.target_t = target_t.float() if target_t is not None else None
        self.target_r = target_r.float() if target_r is not None else None
        self.data_name = data_name
        self.issyn = False if 'real' in data else True
        self.aligned = False if 'unaligned' in data else True

    def eval(self, data, savedir=None, suffix=None, pieapp=None):
        # only the 1st input of the whole minibatch would be evaluated
        self._eval()
        self.set_input(data, 'eval')

        with torch.no_grad():
            self.forward()

            output_t = tensor2im(self.output_t)
            if hasattr(self, 'output_r'):
                output_r = tensor2im(self.output_r)
            target = tensor2im(self.target_t)
            target_r = tensor2im(self.target_r)

            if self.aligned:
                res_t = index.quality_assess(output_t, target)
                res_r = {}
                if hasattr(self, 'output_r'):
                    res_r = index.quality_assess(output_r, target_r, labels='r: ')
                res = {**res_t, **res_r}
            else:
                res = {}

            if savedir is not None:
                if self.data_name is not None:
                    name = os.path.splitext(os.path.basename(self.data_name[0]))[0]
                    savedir = join(savedir, suffix)
                    os.makedirs(savedir, exist_ok=True)
                    
                    save_img_list = [Image.fromarray(tensor2im(self.input).astype(np.uint8)), 
                                     Image.fromarray(tensor2im(self.output_t).astype(np.uint8))]
                    
                    if hasattr(self, 'output_r'):
                        recons = tensor2im(self.output_t + self.output_r - self.output_t*self.output_r)
                        save_img_list.append(Image.fromarray(tensor2im(self.output_r).astype(np.uint8)))
                        save_img_list.append(Image.fromarray(recons.astype(np.uint8)))
                        
                    if hasattr(self, 'output_rr'):
                        save_img_list.append(Image.fromarray(tensor2im(self.output_rr).astype(np.uint8)))
                    
                    self.save_combined_image(savedir, save_img_list, name)
                    
                else:
                    if not os.path.exists(join(savedir, 'transmission_layer')):
                        os.makedirs(join(savedir, 'transmission_layer'))
                        os.makedirs(join(savedir, 'blended'))
                    Image.fromarray(target.astype(np.uint8)).save(
                        join(savedir, 'transmission_layer', str(self._count) + '.png'))
                    Image.fromarray(tensor2im(self.input).astype(np.uint8)).save(
                        join(savedir, 'blended', str(self._count) + '.png'))
                    self._count += 1
            return res
        
    def save_combined_image(self, savedir, imgslist, name):
        if len(imgslist) == 0:
            return
        img_width, img_height = imgslist[0].size  # 使用PIL图像的size属性
        
        num_imgs = len(imgslist)
        num_cols = 2  # 每行两张图片
        num_rows = (num_imgs + 1) // num_cols  # 向上取整得到行数
        
        combined_width = img_width * num_cols
        combined_height = img_height * num_rows
        
        combined_img = Image.new('RGB', (combined_width, combined_height))
        
        for i, img in enumerate(imgslist):
            row = i // num_cols
            col = i % num_cols
            position = (col * img_width, row * img_height)
            combined_img.paste(img, position)
        
        # 调整整个图像的大小，使其宽度和高度都减半
        combined_img = combined_img.resize((combined_width // 2, combined_height // 2), Image.LANCZOS)
        combined_img.save(os.path.join(savedir, name + '_combined_image.png'))

    def test(self, data, savedir=None):
        # only the 1st input of the whole minibatch would be evaluated
        self._eval()
        self.set_input(data, 'test')

        if self.data_name is not None and savedir is not None:
            name = os.path.splitext(os.path.basename(self.data_name[0]))[0]
            if not os.path.exists(join(savedir, name)):
                os.makedirs(join(savedir, name))

            if os.path.exists(join(savedir, name, '{}.png'.format(self.opt.name))):
                return

        with torch.no_grad():
            output_t = self.forward()
            output_t = tensor2im(output_t)
            # if os.path.exists(join(savedir, name,'t_output.png')):
            #     i = 2
            #     while True:
            #         if not os.path.exists(join(savedir, name,'t_output_{}.png'.format(i))):
            #             Image.fromarray(output_t.astype(np.uint8)).save(join(savedir, name,'t_output_{}.png'.format(i)))
            #             break
            #         i += 1
            # else:
            #     Image.fromarray(output_t.astype(np.uint8)).save(join(savedir, name,'t_output.png'))
            if self.data_name is not None and savedir is not None:
                Image.fromarray(output_t.astype(np.uint8)).save(join(savedir, name, '{}.png'.format(self.opt.name)))
                Image.fromarray(tensor2im(self.input).astype(np.uint8)).save(join(savedir, name, 'm_input.png'))

            
class LightRRDistill(LightRRTrainingBase):
    """LightRR training wrapper with VGG19 encoder feature distillation."""
    def name(self):
        return 'LightRRDistill'

    def __init__(self):
        self.epoch = 0
        self.iterations = 0
        # Overwritten in initialize() from --gpu_ids.
        self.device = torch.device('cpu')

    def print_network(self):
        print('--------------------- Model ---------------------')
        print('##################### NetG #####################')
        networks.print_network(self.network)

    def _eval(self):
        self.network.eval()

    def _train(self):
        self.network.train()

    def initialize(self, opt):
        BaseModel.initialize(self, opt)

        # Follow --gpu_ids: torch.device('cuda:0') would ignore a non-zero id
        # and place the network on a different GPU than the input tensors.
        if len(self.gpu_ids) > 0:
            self.device = torch.device('cuda:%d' % self.gpu_ids[0])
        else:
            self.device = torch.device('cpu')

        losses = getattr(models, self.opt.loss)
        self.vgg = None
        self.vgg_normalize = None
        if self.isTrain:
            self.vgg = losses.Vgg19(requires_grad=False).to(self.device)
            self.vgg.eval()
            self.vgg_normalize = losses.MeanShift(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
                norm=True).to(self.device)
            self.vgg_normalize.eval()
        self.network = arch.__dict__[self.opt.inet]().to(self.device)
        self.dwt = DWT_2D('haar').to(self.device)
        self.idwt = IDWT_2D('haar').to(self.device)

        if opt.weight_path is not None and not opt.resume:
            self.network.load_state_dict(torch.load(opt.weight_path)['weight'])
        else:
            networks.init_weights(self.network, init_type=opt.init_type)

        if self.isTrain:
            # network.embeddings is the VGG -> LightRR feature adapter used only
            # by the distillation teacher path; it is never executed at
            # inference. Freeze it so the teacher target stays a fixed signal
            # instead of being co-adapted with the student encoder.
            # (It is still saved/loaded in state_dict, so released checkpoints
            # keep loading unchanged.)
            for param in self.network.embeddings.parameters():
                param.requires_grad = False

            # define loss functions
            # Build every VGG-based loss on top of the single frozen teacher
            # above, so VGG19 is instantiated and loaded exactly once.
            self.loss_dic = losses.init_all_loss(opt, vgg=self.vgg)

            # initialize optimizers
            self.optimizer_G = torch.optim.AdamW(self.network.parameters(), 
                                                lr=opt.lr, betas=(0.9, 0.999), 
                                                weight_decay=1e-4)
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer_G,
                                                                           T_max=opt.nEpochs, 
                                                                           eta_min=1e-6,
                                                                           last_epoch=-1,
                                                                           verbose=False)
            self._init_optimizer([self.optimizer_G])
            
        if opt.resume:
            self.load(self, opt.resume_epoch)
            
        if opt.no_verbose is False:
            self.print_network()

    def optimize_parameters(self, **kwargs):
        self._train()
        self.optimizer_G.zero_grad()
        
        self.forward()
        self.backward_G()
            
        self.optimizer_G.step()
        
    def forward(self):
        input_i = self.input
        # The decoder always consumes student features. VGG is only the
        # stage-1 teacher target and is never part of inference.
        student_features = self.network.encode_student(input_i)
        output_ts, encoder_feat = self.network.decode_from_features(
            student_features, input_i)
        self.student_encoder_features = student_features[0]
        self.teacher_encoder_features = None

        if self.isTrain and self.network.training and self.epoch <= self.opt.distill_epochs:
            # Frozen teacher: VGG19 features mapped by the frozen adapter.
            # Detached so L_distill only updates the student encoder.
            with torch.no_grad():
                vgg_input = self.vgg_normalize(input_i)
                vgg_features = self.vgg(vgg_input, indices=[2, 7, 12, 21])
                teacher_features = self.network.encode_teacher(vgg_features)[0]
            self.teacher_encoder_features = [t.detach() for t in teacher_features]

        out_T = output_ts[-1]
        self.output_t = out_T
        # self.output_r = out_R
        self.output_ts = output_ts
        return out_T
        
    def wave_multi_scale_loss(self, criterion, outputs, target, eta=None):
        if eta is None:
            eta = torch.ones(target.size(0), 1, 1, 1,
                             device=target.device, dtype=target.dtype)
        loss = []
        tar_ll = target.clone()
        
        for sr in outputs[::-1]:
            scale_factor = sr.shape[-1] / tar_ll.shape[-1]
            hr_down = F.interpolate(tar_ll, scale_factor=scale_factor, mode='bicubic')
            loss.append(criterion(sr * eta, hr_down * eta))
            # print(tar_ll.shape, sr.shape, hr_down.shape)
            tar_ll = self.dwt(tar_ll)[:, :3, :, :]
        loss = sum(loss) / len(loss)
        return loss
    
    def backward_G(self):
        self.loss_value = OrderedDict()
        # self.loss_value['TP'] = self.loss_dic['pixel'](self.output_t, self.target_t)
        self.loss_value['mTP'] = self.wave_multi_scale_loss(
                                    self.loss_dic['pixel'], self.output_ts, self.target_t)
        
        self.loss_value['Tvgg'] = self.loss_dic['vgg'](self.output_t, self.target_t) * self.opt.lambda_vgg
        self.loss_value['Tssim'] = self.loss_dic['ssim'](self.output_t, self.target_t) * 0.2
        if self.teacher_encoder_features is not None:
            # Per-scale MSE against the detached teacher features computed in
            # forward(); gradient reaches the student encoder only.
            self.loss_value['Tdistill'] = self.opt.lambda_distill * sum(
                F.mse_loss(student, teacher)
                for student, teacher in zip(
                    self.student_encoder_features, self.teacher_encoder_features)
            ) / len(self.student_encoder_features)
        else:
            self.loss_value['Tdistill'] = self.output_t.new_zeros(())
        self.loss_G = sum(self.loss_value.values())
        # scaler.scale(self.loss_G).backward()
        self.loss_G.backward()        
    
    def get_current_errors(self):
        ret_errors = OrderedDict()
        # ret_errors['lr'] = self.optimizer_G.param_groups[0]['lr']
        ret_errors['all_Loss'] = self.loss_G.item()
        for k, v in self.loss_value.items():
            ret_errors[k] = v.item()
        ret_errors['PSNR'] = meanPSNR(tensor2im(self.output_t), tensor2im(self.target_t))
        if hasattr(self, 'output_r'):
            self.psnr_r['rPSNR'] = meanPSNR(tensor2im(self.output_r), tensor2im(self.target_r))
        # ret_errors['seed'] = self.opt.seed
        return ret_errors

    def load(self, model, resume_epoch=None):
        weight_path = model.opt.weight_path
        state_dict = torch.load(weight_path)
        if resume_epoch is not None:
            model.epoch = resume_epoch
            model.iterations = 0
        else:
            model.epoch = state_dict['epoch']
            model.iterations = state_dict['iterations']
        model.network.load_state_dict(state_dict['weight'])
        if model.isTrain and resume_epoch is None:
            model.optimizer_G.load_state_dict(state_dict['opt_g'])
            model.lr_scheduler.load_state_dict(state_dict['lr_scheduler_g'])

        print('Resume from epoch %d, iteration %d' % (model.epoch, model.iterations))
        return state_dict

    def state_dict(self, save_extra_state=True):
        state_dict = {
            'weight': self.network.state_dict(),
            'epoch': self.epoch,
            'iterations': self.iterations
        }

        if save_extra_state:
            state_dict.update({
                'opt_g': self.optimizer_G.state_dict(),
                'lr_scheduler_g': self.lr_scheduler.state_dict() 
            })

        return state_dict
