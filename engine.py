import time
import os

import torch

import util.util as util
from models import make_model


class MetricsCalculator:
    def __init__(self):
        self.metrics = {}
        
    def reset(self):
        self.metrics = {}

    def update(self, metric_type, sample_count, metric_value):
        if metric_type not in self.metrics:
            self.metrics[metric_type] = {}
            self.metrics[metric_type] = {'count': 0, 'sum': 0}
            
        self.metrics[metric_type]['count'] += sample_count
        self.metrics[metric_type]['sum'] += metric_value * sample_count

    def get(self):
        averages = {}
        for metric_type, data in self.metrics.items():
            count = data['count']
            if count > 0:
                metric_average = data['sum'] / count
                averages[metric_type] = metric_average
                
        return averages
    
    def __str__(self):
        averages = self.get()
        keys = averages.keys()
        res = ''
        for key in keys:
            res += (key + ': %.4f' % averages[key] + ' | ')
        return res

class Engine(object):
    def __init__(self, opt, **kwargs):
        self.opt = opt
        self.model = None
        self.best_results = {}    # 用来记录指标，从而保存最佳的模型权重
        self.all_average = MetricsCalculator()
        self.__setup(**kwargs)

    def __setup(self, **kwargs):
        self.basedir = self.opt.savedir
        os.makedirs(self.basedir, exist_ok=True)

        opt = self.opt

        """Model"""
        self.model = make_model(self.opt.model)()  # models.__dict__[self.opt.model]()
        self.model.initialize(opt, **kwargs)
        if not opt.no_log:
            self.logger = util.get_logger(os.path.join(self.basedir, 'logs', 'log'))

    def train(self, train_loader, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # 释放显存.
        if self.epoch != 0 and not self.opt.no_log:
            self.logger.info('Epoch: %d, %s, %s' % (self.epoch, 'Avg'.ljust(10), str(self.all_average)))
        self.epoch += 1
        self.all_average.reset()
        avg_meters = util.AverageMeters()
        opt = self.opt
        model = self.model

        epoch_start_time = time.time()
        for batch_idx, data in enumerate(train_loader):
            model.set_input(data, mode='train')
            kwargs['batch_idx'] = batch_idx
            kwargs['len_train_loader'] = len(train_loader)
            model.optimize_parameters(**kwargs)

            errors = model.get_current_errors()
            avg_meters.update(errors)
            util.progress_bar(batch_idx, len(train_loader), "lr: %.7f | " % self.model.optimizer_G.param_groups[0]['lr'] + str(avg_meters))

            self.iterations += 1
        
        if hasattr(self.model, 'lr_scheduler'):
            lr = self.model.lr_scheduler.get_last_lr()[0]
            self.model.lr_scheduler.step()
        elif hasattr(self.model, 'optimizer_G'):
            lr = self.model.optimizer_G.param_groups[0]['lr']
        else:
            lr = self.opt.lr
        if not self.opt.no_log:
            self.logger.info('Epoch: %d, Iter: %d, %s, lr: %f' % (self.epoch, self.iterations, str(avg_meters), lr))
        
        if not self.opt.no_log:
            if self.epoch % opt.save_epoch_freq == 0:
                print('saving the model at epoch %d, iters %d' %
                      (self.epoch, self.iterations))
                model.save()

            print('saving the latest model at the end of epoch %d, iters %d' %
                  (self.epoch, self.iterations))
            model.save(label='latest')

            print('Time Taken: %d sec' %
                  (time.time() - epoch_start_time))

        try:
            train_loader.reset()
        except:
            pass

    def eval(self, val_loader, dataset_name, savedir='./tmp', loss_key=None, max_save_size=None, **kwargs):
        if 'suffix' in kwargs:
            dataset_name = kwargs['suffix']
        if savedir is not None:
            os.makedirs(savedir, exist_ok=True)
            self.f = open(os.path.join(savedir, 'metrics.txt'), 'a+')
            self.f.write(dataset_name + '\n')
        avg_meters = util.AverageMeters()
        model = self.model
        opt = self.opt
        
        with torch.no_grad():
            for i, data in enumerate(val_loader):
                if opt.selected and data['fn'][0].split('.')[0] not in opt.selected:
                    continue
                if max_save_size is not None and i > max_save_size:
                    index = model.eval(data, savedir=None, **kwargs)
                else:
                    index = model.eval(data, savedir=savedir, **kwargs)

                if savedir is not None:
                    value = ','.join([str(index[k]) for k in index])
                    self.f.write(f"{data['fn'][0]},{value}\n")
                avg_meters.update(index)
                util.progress_bar(i, len(val_loader), str(avg_meters))

        if not opt.no_log:
            self.logger.info('Epoch: %d, %s, %s' % (self.epoch, dataset_name[:10].ljust(10), str(avg_meters)))

        if savedir is not None:
            self.f.close()

        for key in avg_meters.keys():
            self.all_average.update(key, len(val_loader), avg_meters[key])

        if loss_key is not None:
            if dataset_name not in self.best_results:
                self.best_results[dataset_name] = avg_meters[loss_key]
            if avg_meters[loss_key] <= self.best_results[dataset_name]:
                self.best_results[dataset_name] = avg_meters[loss_key]

                model.save(label='best_{}_{}'.format(dataset_name, loss_key))

                if not self.opt.no_log:
                    self.logger.info('saving the best {} model in {} at the end of epoch {},'.format(
                        loss_key, dataset_name, self.epoch))

        return avg_meters

    def test(self, test_loader, savedir=None, **kwargs):
        model = self.model
        with torch.no_grad():
            for i, data in enumerate(test_loader):
                model.test(data, savedir=savedir, **kwargs)
                util.progress_bar(i, len(test_loader))

    def save_model(self):
        self.model.save()

    @property
    def iterations(self):
        return self.model.iterations

    @iterations.setter
    def iterations(self, i):
        self.model.iterations = i

    @property
    def epoch(self):
        return self.model.epoch

    @epoch.setter
    def epoch(self, e):
        self.model.epoch = e
