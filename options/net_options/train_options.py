from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        # new args
        self.parser.add_argument(
            '--preset',
            type=str,
            default='L',
            choices=['S', 'L'],
            help='training preset that selects dataset implementation and fusion settings')
        self.parser.add_argument(
            '--data_root',
            type=str,
            default=None,
            help='override dataset root; defaults to ./datasets_link/reflection-removal or --base_dir')
        self.parser.add_argument('--short_eval', action='store_true', default=False, help='only eval in real\'22s')
        
        self.parser.add_argument('--nEpochs', '-n', type=int, default=80,
                                 help='# of epochs: 40 distillation + 40 fine-tuning by default')
        self.parser.add_argument('--distill_epochs', type=int, default=40,
                                 help='initial epochs using VGG feature distillation')
        self.parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate for adam')
        self.parser.add_argument('--wd', type=float, default=0, help='weight decay for adam')

        self.parser.add_argument('--SynTrain_set', type=str, default='all', help='Number of synthesized training sets')
        self.parser.add_argument('--real20_size', type=int, default=420, help='scale images to compat size')
        self.parser.add_argument('--batchSize', '-b', type=int, default=1, help='input batch size')
        self.parser.add_argument('--val_size', type=int, default=999999, help='Number of synthesized test sets')

        self.parser.add_argument('--save_epoch_freq', type=int, default=1,
                                 help='frequency of saving checkpoints at the end of epochs')
        self.parser.add_argument('--debug', action='store_true',
                                 help='only do one epoch and displays at each iteration')
        self.parser.add_argument('--if_align', action='store_true', default=True, help='if align 4x')

        self.parser.add_argument('--weight_dir', type=str, default='')
        self.parser.add_argument('--base_dir', type=str, default='./datasets_link/reflection-removal',
                                 help='dataset root; --data_root takes precedence over this')

        self.parser.add_argument('--debug_eval', action='store_true',
                                 help='if specified, do not flip the images for data augmentation')
        self.parser.add_argument('--selected', type=str, nargs='+')

        # for discriminator
        self.parser.add_argument('--gan_type', type=str, default='rasgan',
                                 help='gan/sgan : Vanilla GAN; rasgan : relativistic gan')

        # loss weight
        self.parser.add_argument('--lambda_gan', type=float, default=0.01, help='weight for gan loss')
        self.parser.add_argument('--lambda_vgg', type=float, default=0.01, help='weight for vgg loss')
        self.parser.add_argument('--lambda_distill', type=float, default=1.0,
                                 help='weight for per-scale encoder MSE distillation')
        self.isTrain = True
