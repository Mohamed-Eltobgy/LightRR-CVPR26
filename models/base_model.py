import os
import torch
import util.util as util
from tools import mutils


class BaseModel:
    def name(self):
        return self.__class__.__name__.lower()

    def initialize(self, opt):
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.Tensor = torch.cuda.FloatTensor if self.gpu_ids else torch.Tensor
        last_split = opt.checkpoints_dir.split('/')[-1]
        if opt.resume and last_split != 'checkpoints' and (last_split != opt.name or opt.supp_eval):
            self.save_dir = opt.checkpoints_dir
            self.model_save_dir = os.path.join(opt.checkpoints_dir.replace(opt.checkpoints_dir.split('/')[-1], ''),
                                               opt.name, 'weights', mutils.get_formatted_time())
        else:
            self.save_dir = opt.savedir
            self.model_save_dir = os.path.join(self.save_dir, 'weights')
        self._count = 0

    def set_input(self, input):
        self.input = input

    def forward(self, mode='train'):
        pass

    # used in test time, no backprop
    def test(self):
        pass

    def optimize_parameters(self, **kwargs):
        pass

    def get_current_errors(self):
        return {}

    def save(self, label=None):
        epoch = self.epoch
        iterations = self.iterations

        os.makedirs(self.model_save_dir, exist_ok=True)
        if label is None:
            model_name = os.path.join(self.model_save_dir, self.opt.name + '_%03d_%08d.pt' % ((epoch), (iterations)))
        else:
            model_name = os.path.join(self.model_save_dir, self.opt.name + '_' + label + '.pt')
            
        if util.pc_available_space(self.model_save_dir) >= 200:
            torch.save(self.state_dict(), model_name)
        else:
            if os.path.exists(model_name):
                os.remove(model_name)
                torch.save(self.state_dict(), model_name)
            else:
                print("Insufficient space to save the model. Aborting save operation.")
                print(model_name, "DO NOT SAVE!!!!!!!!")

    def _init_optimizer(self, optimizers):
        self.optimizers = optimizers
        for optimizer in self.optimizers:
            util.set_opt_param(optimizer, 'initial_lr', self.opt.lr)
            util.set_opt_param(optimizer, 'weight_decay', self.opt.wd)
