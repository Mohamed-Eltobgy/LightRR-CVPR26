import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vgg import Vgg19
from models.base_block import SSIMLoss, FocalFrequencyLoss, MMDLoss


def compute_grad(img):
    gradx = img[..., 1:, :] - img[..., :-1, :]
    grady = img[..., 1:] - img[..., :-1]
    return gradx, grady

class KurtosisLoss(nn.Module):
    def __init__(self):
        super(KurtosisLoss, self).__init__()
        
    def kurtosis(self, img):
        y = img - torch.mean(img)
        a = torch.mean(torch.pow(y, 4))
        b = torch.mean(y ** 2) ** 2
        k = a / (b + 1e-9)
        return k / 50.

    def forward(self, G_pred1, G_pred2):

        k1 = self.kurtosis(G_pred1)
        k2 = self.kurtosis(G_pred2)
        loss = k1 + k2

        return loss


# Decide which device we want to run on
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



class GradientLoss(nn.Module):
    def __init__(self):
        super(GradientLoss, self).__init__()
        self.loss = nn.L1Loss()

    def forward(self, predict, target):
        predict_gradx, predict_grady = compute_grad(predict)
        target_gradx, target_grady = compute_grad(target)

        return self.loss(predict_gradx, target_gradx) + self.loss(predict_grady, target_grady)

class FFTLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.criterion = torch.nn.L1Loss(reduction=reduction)

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)

        return self.loss_weight * self.criterion(pred_fft, target_fft)
    
class MultipleLoss(nn.Module):
    def __init__(self, losses, weight=None):
        super(MultipleLoss, self).__init__()
        self.losses = nn.ModuleList(losses)
        self.weight = weight or [1 / len(self.losses)] * len(self.losses)

    def forward(self, predict, target):
        total_loss = 0
        for weight, loss in zip(self.weight, self.losses):
            total_loss += loss(predict, target) * weight
        return total_loss


class MeanShift(nn.Conv2d):
    def __init__(self, data_mean, data_std, data_range=1, norm=True):
        """norm (bool): normalize/denormalize the stats"""
        c = len(data_mean)
        super(MeanShift, self).__init__(c, c, kernel_size=1)
        std = torch.Tensor(data_std)
        self.weight.data = torch.eye(c).view(c, c, 1, 1)
        if norm:
            self.weight.data.div_(std.view(c, 1, 1, 1))
            self.bias.data = -1 * data_range * torch.Tensor(data_mean)
            self.bias.data.div_(std)
        else:
            self.weight.data.mul_(std.view(c, 1, 1, 1))
            self.bias.data = data_range * torch.Tensor(data_mean)
        self.requires_grad = False


class VGGLoss(nn.Module):
    def __init__(self, vgg=None, weights=None, indices=None, normalize=True):
        super(VGGLoss, self).__init__()
        if vgg is None:
            self.vgg = Vgg19().to(device)
        else:
            # Share an already-constructed teacher instead of allocating another
            # copy of VGG19 (the training wrapper builds one and passes it in).
            self.vgg = vgg
        self.criterion = nn.L1Loss()
        self.weights = weights or [1.0 / 2.6, 1.0 / 4.8, 1.0 / 3.7, 1.0 / 5.6, 10 / 1.5]
        self.indices = indices or [2, 7, 12, 21, 30]
        if normalize:
            vgg_device = next(self.vgg.parameters()).device
            self.normalize = MeanShift(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], norm=True).to(vgg_device)
        else:
            self.normalize = None

    def forward(self, x, y):
        if self.normalize is not None:
            x = self.normalize(x.float())
            y = self.normalize(y.float())
        indices = []
        for i in range(len(self.weights)):
            if self.weights[i] > 0:
                indices.append(self.indices[i])
        x_vgg, y_vgg = self.vgg(x, indices), self.vgg(y, indices)
        loss = 0
        for i in range(len(x_vgg)):
            loss += self.weights[i] * self.criterion(x_vgg[i], y_vgg[i].detach())

        return loss

class ReconsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, outputs, input_i):
        total_output = torch.zeros_like(input_i)  # 创建一个与输入相同形状的张量，用于累加输出
        for output in outputs:
            total_output += output  # 将输出列表中的张量累加到一起

        content_diff = self.criterion(total_output, input_i)
        return content_diff

class ReconsVggLoss(nn.Module):
    def __init__(self, vgg=None):
        super().__init__()
        self.criterion = VGGLoss(vgg)

    def forward(self, outputs, input_i):
        """
        T和R都放到output里
        """
        total_output = torch.zeros_like(input_i)  # 创建一个与输入相同形状的张量，用于累加输出
        for output in outputs:
            total_output += output  # 将输出列表中的张量累加到一起

        content_diff = self.criterion(torch.clip(total_output, 0, 1), input_i)
        return content_diff

class ExclusionLoss(nn.Module):
    def __init__(self, level=3, eps=1e-6):
        super().__init__()
        self.level = level
        self.eps = eps

    def forward(self, img_T, img_R):
        grad_x_loss = []
        grad_y_loss = []

        for l in range(self.level):
            grad_x_T, grad_y_T = compute_grad(img_T)
            grad_x_R, grad_y_R = compute_grad(img_R)

            alphax = (2.0 * torch.mean(torch.abs(grad_x_T))) / (torch.mean(torch.abs(grad_x_R)) + self.eps)
            alphay = (2.0 * torch.mean(torch.abs(grad_y_T))) / (torch.mean(torch.abs(grad_y_R)) + self.eps)

            gradx1_s = (torch.sigmoid(grad_x_T) * 2) - 1  # mul 2 minus 1 is to change sigmoid into tanh
            grady1_s = (torch.sigmoid(grad_y_T) * 2) - 1
            gradx2_s = (torch.sigmoid(grad_x_R * alphax) * 2) - 1
            grady2_s = (torch.sigmoid(grad_y_R * alphay) * 2) - 1

            grad_x_loss.append(((torch.mean(torch.mul(gradx1_s.pow(2), gradx2_s.pow(2)))) + self.eps) ** 0.25)
            grad_y_loss.append(((torch.mean(torch.mul(grady1_s.pow(2), grady2_s.pow(2)))) + self.eps) ** 0.25)

            img_T = F.interpolate(img_T, scale_factor=0.5, mode='bilinear')
            img_R = F.interpolate(img_R, scale_factor=0.5, mode='bilinear')
        loss_gradxy = torch.sum(sum(grad_x_loss) / 3) + torch.sum(sum(grad_y_loss) / 3)

        return loss_gradxy / 2


class GANLoss(nn.Module):
    def __init__(self, use_l1=True, target_real_label=1.0, target_fake_label=0.0,
                 tensor=torch.cuda.FloatTensor):
        super(GANLoss, self).__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.real_label_var = None
        self.fake_label_var = None
        self.Tensor = tensor
        if use_l1:
            self.loss = nn.L1Loss()
        else:
            self.loss = nn.BCEWithLogitsLoss()  # absorb sigmoid into BCELoss

    def get_target_tensor(self, input, target_is_real):
        target_tensor = None
        if target_is_real:
            create_label = ((self.real_label_var is None) or
                            (self.real_label_var.numel() != input.numel()))
            if create_label:
                real_tensor = self.Tensor(input.size()).fill_(self.real_label)
                self.real_label_var = real_tensor
            target_tensor = self.real_label_var
        else:
            create_label = ((self.fake_label_var is None) or
                            (self.fake_label_var.numel() != input.numel()))
            if create_label:
                fake_tensor = self.Tensor(input.size()).fill_(self.fake_label)
                self.fake_label_var = fake_tensor
            target_tensor = self.fake_label_var
        return target_tensor

    def __call__(self, input, target_is_real):
        if isinstance(input, list):
            loss = 0
            for input_i in input:
                target_tensor = self.get_target_tensor(input_i, target_is_real)
                loss += self.loss(input_i, target_tensor)
            return loss
        else:
            target_tensor = self.get_target_tensor(input, target_is_real)
            return self.loss(input, target_tensor)


class DiscLoss():
    def name(self):
        return 'SGAN'

    def initialize(self, opt, tensor):
        self.criterionGAN = GANLoss(use_l1=False, tensor=tensor)

    def get_g_loss(self, net, realA, fakeB, realB):
        # First, G(A) should fake the discriminator
        pred_fake = net.forward(fakeB)
        return self.criterionGAN(pred_fake, 1)

    def get_loss(self, net, realA=None, fakeB=None, realB=None):
        pred_fake = None
        pred_real = None
        loss_D_fake = 0
        loss_D_real = 0
        # Fake
        # stop backprop to the generator by detaching fake_B
        # Generated Image Disc Output should be close to zero

        if fakeB is not None:
            pred_fake = net.forward(fakeB.detach())
            loss_D_fake = self.criterionGAN(pred_fake, 0)

        # Real
        if realB is not None:
            pred_real = net.forward(realB)
            loss_D_real = self.criterionGAN(pred_real, 1)

        # Combined loss
        loss_D = (loss_D_fake + loss_D_real) * 0.5
        return loss_D, pred_fake, pred_real


class DiscLossR(DiscLoss):
    # RSGAN from
    # https://arxiv.org/abs/1807.00734
    def name(self):
        return 'RSGAN'

    def initialize(self, opt, tensor):
        DiscLoss.initialize(self, opt, tensor)
        self.criterionGAN = GANLoss(use_l1=False, tensor=tensor)

    def get_g_loss(self, net, realA, fakeB, realB, pred_real=None):
        if pred_real is None:
            pred_real = net.forward(realB)
        pred_fake = net.forward(fakeB)
        return self.criterionGAN(pred_fake - pred_real, 1)

    def get_loss(self, net, realA, fakeB, realB):
        pred_real = net.forward(realB)
        pred_fake = net.forward(fakeB.detach())

        loss_D = self.criterionGAN(pred_real - pred_fake, 1)  # BCE_stable loss
        return loss_D, pred_fake, pred_real


class DiscLossRa(DiscLoss):
    # RaSGAN from
    # https://arxiv.org/abs/1807.00734
    def name(self):
        return 'RaSGAN'

    def initialize(self, opt, tensor):
        DiscLoss.initialize(self, opt, tensor)
        self.criterionGAN = GANLoss(use_l1=False, tensor=tensor)

    def get_g_loss(self, net, realA, fakeB, realB, pred_real=None):
        if pred_real is None:
            pred_real = net.forward(realB)
        pred_fake = net.forward(fakeB)

        loss_G = self.criterionGAN(pred_real - torch.mean(pred_fake, dim=0, keepdim=True), 0)
        loss_G += self.criterionGAN(pred_fake - torch.mean(pred_real, dim=0, keepdim=True), 1)
        return loss_G * 0.5

    def get_loss(self, net, realA, fakeB, realB):
        pred_real = net.forward(realB)
        pred_fake = net.forward(fakeB.detach())

        loss_D = self.criterionGAN(pred_real - torch.mean(pred_fake, dim=0, keepdim=True), 1)
        loss_D += self.criterionGAN(pred_fake - torch.mean(pred_real, dim=0, keepdim=True), 0)
        return loss_D * 0.5, pred_fake, pred_real
    
    def my_get_loss(self, net, fakeB, realB):
        pred_real = net.forward(realB)
        pred_fake = net.forward(fakeB.detach())

        loss_D = self.criterionGAN(pred_real - torch.mean(pred_fake, dim=0, keepdim=True), 1)
        loss_D += self.criterionGAN(pred_fake - torch.mean(pred_real, dim=0, keepdim=True), 0)
        return loss_D * 0.5, pred_fake, pred_real

class ESULoss(nn.Module):
    """
    这个是取指数的，单拎出来测试效果不好
    """
    def __init__(self):
        super(ESULoss, self).__init__()
        self.criterion = nn.L1Loss()
    
    def forward(self, srs, vars, hr):
        loss = []
        for sr, var in zip(srs, vars):
            scale_factor = sr.shape[-1] / hr.shape[-1]
            hr_down = F.interpolate(hr, scale_factor=scale_factor, mode='bicubic')
            s = torch.exp(-var)
            sr_ = torch.mul(sr, s)
            hr_ = torch.mul(hr_down, s)
            loss.append(self.criterion(sr_, hr_) + 2 * torch.mean(var))
        loss = sum(loss) / len(loss)
        return loss


class myESULoss(nn.Module):
    def __init__(self):
        super(myESULoss, self).__init__()
        self.criterion = nn.L1Loss()
    
    def forward(self, srs, vars, hr):
        loss = []
        for sr, var in zip(srs, vars):
            scale_factor = sr.shape[-1] / hr.shape[-1]
            hr_down = F.interpolate(hr, scale_factor=scale_factor, mode='bicubic')
            theta = torch.clamp(var, min=1e-5)
            ln_theta = torch.log(theta)
            sr_ = torch.div(sr, theta)
            hr_ = torch.div(hr_down, theta)
            loss.append(self.criterion(sr_, hr_) + 2 * torch.mean(ln_theta))
        loss = sum(loss) / len(loss)
        return loss


class UDLoss(nn.Module):
    def __init__(self):
        super(UDLoss, self).__init__()
        self.criterion = nn.L1Loss()
    
    def forward(self, srs, vars, hr):
        loss = []
        for sr, var in zip(srs, vars):
            b, c, h, w = var.shape
            scale_factor = sr.shape[-1] / hr.shape[-1]
            hr_down = F.interpolate(hr, scale_factor=scale_factor, mode='bicubic')
            s1 = var.view(b, c, -1)
            pmin = torch.min(s1, dim=-1)
            pmin = pmin[0].unsqueeze(dim=-1).unsqueeze(dim=-1)
            s = var
            s = s - pmin+1
            sr_ = torch.mul(sr, s)
            hr_ = torch.mul(hr_down, s)
            loss.append(self.criterion(sr_, hr_))
            
        loss = sum(loss) / len(loss)
        return loss
    

class PSNRLoss(nn.Module):
    def __init__(self, max_pixel_value=1.0):
        """
        PSNR Loss
        :param max_pixel_value: 最大像素值，用于归一化。根据输入数据的范围调整，默认为1.0。
        """
        super(PSNRLoss, self).__init__()
        self.max_pixel_value = max_pixel_value

    def forward(self, img1, img2):
        """
        计算两个图像之间的PSNR损失
        :param img1: 预测图像
        :param img2: 目标图像
        :return: PSNR损失
        """
        mse_loss = F.mse_loss(img1, img2)
        if mse_loss == 0:
            return torch.tensor(float('inf'))
        psnr = 20 * torch.log10(self.max_pixel_value / torch.sqrt(mse_loss))
        return -psnr  # 返回负PSNR作为损失，因为优化时是最小化损失
    

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""
    def __init__(self, eps=1e-4):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean((diff * diff) + (self.eps*self.eps))
        return loss


def init_all_loss(opt, vgg=None):
    """Build the loss dictionary.

    Pass ``vgg`` to share a single VGG19 teacher with ``VGGLoss`` /
    ``ReconsVggLoss``; otherwise each of them loads its own copy.
    """
    loss_dic = {}
    pixel_loss = MultipleLoss([nn.MSELoss(), GradientLoss()], [0.3, 0.6])
    loss_dic['pixel'] = pixel_loss
    loss_dic['ssim'] = SSIMLoss()
    loss_dic['recons_vgg'] = ReconsVggLoss(vgg)
    loss_dic['exclu'] = ExclusionLoss(level=3)
    loss_dic['esu'] = ESULoss()
    loss_dic['myesu'] = myESULoss()
    loss_dic['udl'] = UDLoss()
    loss_dic['recons'] = ReconsLoss()
    loss_dic['vgg'] = VGGLoss(vgg)
    loss_dic['psnr'] = PSNRLoss()
    loss_dic['fft'] = FFTLoss()
    loss_dic['l1'] = nn.L1Loss()
    loss_dic['l2'] = nn.MSELoss()
    loss_dic['grad'] = GradientLoss()
    loss_dic['CharbonnierLoss'] = CharbonnierLoss()
    if opt.lambda_gan > 0:
        if opt.gan_type == 'sgan' or opt.gan_type == 'gan':
            disc_loss = DiscLoss()
        elif opt.gan_type == 'rsgan':
            disc_loss = DiscLossR()
        elif opt.gan_type == 'rasgan':
            disc_loss = DiscLossRa()
        else:
            raise ValueError("GAN [%s] not recognized." % opt.gan_type)
        disc_loss.initialize(opt, torch.cuda.FloatTensor)
        loss_dic['gan'] = disc_loss

    loss_dic['ffl'] = FocalFrequencyLoss()
    loss_dic['mmd'] = MMDLoss()
    loss_dic['Kurtosis'] = KurtosisLoss()
    # loss_dic['gan'] = GANLoss(use_l1=False)
    return loss_dic
