import os
import sys
import random
import types
import numpy as np

import torch
import torch.distributed as dist
import torch.backends.cudnn as cudnn
import torch.nn as nn

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from options.net_options.train_options import TrainOptions
from engine import Engine
import train as train_helpers


class StudentForward(nn.Module):
    """
    DDP adapter.

    LightRR uses custom methods encode_student() and
    decode_from_features(). This adapter puts those operations
    inside the DDP forward call.
    """

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, input_image):
        features = self.network.encode_student(input_image)

        output_ts, encoder_feat = self.network.decode_from_features(
            features, input_image
        )

        return output_ts, features[0]


def ddp_model_forward(self):
    """
    Use DDP during training, but bypass DDP during evaluation.
    """
    if self.network.training:
        # Distributed training: synchronize gradients across GPUs.
        output_ts, student_features = self._ddp_student(self.input)
    else:
        # Evaluation: rank 0 uses the original network directly.
        # No DDP collectives are needed.
        with torch.no_grad():
            features = self.network.encode_student(self.input)
            output_ts, _ = self.network.decode_from_features(
                features, self.input
            )
            student_features = features[0]

    self.student_encoder_features = student_features
    self.teacher_encoder_features = None

    if self.isTrain and self.network.training and self.epoch <= self.opt.distill_epochs:
        with torch.no_grad():
            vgg_input = self.vgg_normalize(self.input)
            vgg_features = self.vgg(
                vgg_input,
                indices=[2, 7, 12, 21]
            )
            teacher_features = self.network.encode_teacher(vgg_features)[0]

        self.teacher_encoder_features = [
            t.detach() for t in teacher_features
        ]

    self.output_t = output_ts[-1]
    self.output_ts = output_ts

    return self.output_t


def setup_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl")

    return local_rank, world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    local_rank, world_size = setup_distributed()
    rank = dist.get_rank()
    is_main = rank == 0

    try:
        opt = TrainOptions().parse()
        torch.cuda.set_device(local_rank)
        opt.gpu_ids = [local_rank]

        if world_size != 2:
            raise RuntimeError(
                f"This setup expects 2 GPUs, but WORLD_SIZE={world_size}"
            )

        # Keep a copy of the requested global batch size.
        global_batch_size = opt.batchSize

        if global_batch_size % world_size != 0:
            raise ValueError(
                "Global batch size must be divisible by the number of GPUs."
            )

        # Four samples per GPU = global batch size 8.
        opt.batchSize = global_batch_size // world_size

        # Each process must use its own GPU.
        opt.gpu_ids = [local_rank]

        # Only rank 0 writes logs and checkpoints.
        if not is_main:
            opt.no_log = True
            opt.no_verbose = True

        # Make the output directory identical on both processes.
        savedir_list = [opt.savedir if is_main else None]
        dist.broadcast_object_list(savedir_list, src=0)
        opt.savedir = savedir_list[0]

        os.makedirs(opt.savedir, exist_ok=True)

        # Different random streams on each GPU.
        seed = int(opt.seed) + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

        if opt.debug:
            raise RuntimeError(
                "Do not use --debug for this DDP training script."
            )

        datadir = train_helpers._resolve_data_root(opt)

        if opt.preset not in {"S", "L"}:
            raise ValueError(f"Unsupported preset: {opt.preset}")

        # Build the original dataset using the repository's own code.
        base_loader = train_helpers._build_dual_train_loader(opt, datadir)

        # Distributed sampler gives each GPU a different part of the data.
        train_sampler = DistributedSampler(
            base_loader.dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )

        train_loader = DataLoader(
            base_loader.dataset,
            batch_size=opt.batchSize,
            sampler=train_sampler,
            shuffle=False,
            num_workers=opt.nThreads,
            pin_memory=True,
            drop_last=True,
            collate_fn=base_loader.collate_fn
        )

        # Only rank 0 needs evaluation loaders.
        eval_loaders = None
        if is_main:
            eval_loaders = train_helpers._build_dual_eval_loaders(
                opt, datadir
            )

        # Initialize the original LightRR model and its optimizer.
        engine = Engine(opt)
        model = engine.model

        # Wrap the student network for distributed gradient synchronization.
        model._ddp_student = DDP(
            StudentForward(model.network),
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False
        )

        # Make optimize_parameters() use the DDP forward path.
        model.forward = types.MethodType(ddp_model_forward, model)

        if not opt.resume:
            for optimizer in model.optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = opt.lr

        if is_main:
            print("\n========== DDP TRAINING ==========")
            print(f"GPUs: {world_size}")
            print(f"Global batch size: {global_batch_size}")
            print(f"Batch per GPU: {opt.batchSize}")
            print(f"Training samples per epoch: {len(train_loader) * global_batch_size}")
            print(f"Epochs: {opt.nEpochs}")
            print(f"Dataset root: {datadir}")
            print("==================================\n")

        result_dir = os.path.join(opt.savedir, "results")

        # Match the locally patched single-GPU loop: exactly nEpochs epochs.
        while engine.epoch < opt.nEpochs:

            # Ensure a new distributed shuffle each epoch.
            train_sampler.set_epoch(engine.epoch)

            if engine.epoch >= 20:
                model.opt.lambda_gan = 0.01

            if is_main:
                print(f"\nStarting epoch {engine.epoch + 1}")

            engine.train(train_loader)

            # Wait until both GPUs finish training before evaluation.
            dist.barrier()

            if is_main:
                save_dir = os.path.join(
                    result_dir,
                    "%03d" % engine.epoch
                )
                os.makedirs(save_dir, exist_ok=True)

                if opt.short_eval:
                    engine.eval(
                        eval_loaders["nature"],
                        dataset_name="testdata_nature20",
                        savedir=save_dir,
                        suffix="nature20"
                    )
                else:
                    engine.eval(
                        eval_loaders["real"],
                        dataset_name="testdata_real20",
                        savedir=save_dir,
                        suffix="real20"
                    )
                    engine.eval(
                        eval_loaders["solidobject"],
                        dataset_name="testdata_solidobject",
                        savedir=save_dir,
                        suffix="solidobject"
                    )
                    engine.eval(
                        eval_loaders["postcard"],
                        dataset_name="testdata_postcard",
                        savedir=save_dir,
                        suffix="postcard"
                    )
                    engine.eval(
                        eval_loaders["wild"],
                        dataset_name="testdata_wild",
                        savedir=save_dir,
                        suffix="wild"
                    )

            # Keep both processes in sync before starting the next epoch.
            dist.barrier()

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
