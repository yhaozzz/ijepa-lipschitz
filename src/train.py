# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_LOCALID']
except Exception:
    pass

import copy
import logging
import math
import sys
import yaml

import numpy as np

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.utils import apply_masks
from src.utils.distributed import (
    init_distributed,
    AllReduce
)
from src.utils.logging import (
    CSVLogger,
    gpu_timer,
    grad_logger,
    AverageMeter)
from src.utils.tensors import repeat_interleave_batch
from src.datasets.imagenet1k import make_imagenet1k

from src.helper import (
    load_checkpoint,
    init_model,
    init_opt)
from src.transforms import make_transforms

# --
log_timings = True
log_freq = 10
checkpoint_freq = 50
# --

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def main(args, resume_preempt=False):

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    load_model = args['meta']['load_checkpoint'] or resume_preempt
    r_file = args['meta']['read_checkpoint']
    copy_data = args['meta']['copy_data']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']
    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # -- DATA
    use_gaussian_blur = args['data']['use_gaussian_blur']
    use_horizontal_flip = args['data']['use_horizontal_flip']
    use_color_distortion = args['data']['use_color_distortion']
    color_jitter = args['data']['color_jitter_strength']
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    root_path = args['data']['root_path']
    image_folder = args['data']['image_folder']
    crop_size = args['data']['crop_size']
    crop_scale = args['data']['crop_scale']
    # --

    # -- MASK
    allow_overlap = args['mask']['allow_overlap']  # whether to allow overlap b/w context and target blocks
    patch_size = args['mask']['patch_size']  # patch-size for model training
    num_enc_masks = args['mask']['num_enc_masks']  # number of context blocks
    min_keep = args['mask']['min_keep']  # min number of patches in context block
    enc_mask_scale = args['mask']['enc_mask_scale']  # scale of context blocks
    num_pred_masks = args['mask']['num_pred_masks']  # number of target blocks
    pred_mask_scale = args['mask']['pred_mask_scale']  # scale of target blocks
    aspect_ratio = args['mask']['aspect_ratio']  # aspect ratio of target blocks
    # --

    # -- OPTIMIZATION
    ema = args['optimization']['ema']
    ipe_scale = args['optimization']['ipe_scale']  # scheduler scale factor (def: 1.0)
    wd = float(args['optimization']['weight_decay'])
    final_wd = float(args['optimization']['final_weight_decay'])
    num_epochs = args['optimization']['epochs']
    warmup = args['optimization']['warmup']
    start_lr = args['optimization']['start_lr']
    lr = args['optimization']['lr']
    final_lr = args['optimization']['final_lr']

    # -- LOGGING
    folder = args['logging']['folder']
    tag = args['logging']['write_tag']
    os.makedirs(folder, exist_ok=True)

    # -- OPTIONAL LATENT WORLD-MODEL FIRST-ORDER GEOMETRY (IDEA 3: LWM-JVP)
    use_lwm = args['meta'].get('use_lwm', False)
    lwm_lam = float(args['meta'].get('lwm_lam', 0.05))
    lwm_kappa = float(args['meta'].get('lwm_kappa', 1.5))
    lwm_bs = int(args['meta'].get('lwm_bs', 16))
    lwm_every = int(args['meta'].get('lwm_every', 2))
    lwm_warmup = int(args['meta'].get('lwm_warmup', 2))

    # -- OPTIONAL TANGENT JVP BI-LIPSCHITZ & VICREG REGULARIZATION
    use_jvp = args['meta'].get('use_jvp', False)
    jvp_lam = float(args['meta'].get('jvp_lam', 0.02))
    jvp_kappa = float(args['meta'].get('jvp_kappa', 2.0))
    jvp_bs = int(args['meta'].get('jvp_bs', 8))
    jvp_every = int(args['meta'].get('jvp_every', 4))
    jvp_warmup = int(args['meta'].get('jvp_warmup', 5))
    use_vicreg = args['meta'].get('use_vicreg', False)
    vicreg_lam = float(args['meta'].get('vicreg_lam', 0.02))

    def forward_encoder_pre_norm(raw_enc, x_in):
        x = raw_enc.patch_embed(x_in)
        pos_embed = raw_enc.interpolate_pos_encoding(x, raw_enc.pos_embed)
        x = x + pos_embed
        for blk in raw_enc.blocks:
            x = blk(x)
        return x.mean(dim=1)

    def vicreg_var_cov_loss(z_pool, gamma=0.85, cov_weight=0.04):
        B_v, D_v = z_pool.shape
        z_v = F.layer_norm(z_pool.float(), (D_v,))
        z_v = z_v - z_v.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_v.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(gamma - std).mean()
        cov = (z_v.T @ z_v) / max(B_v - 1, 1)
        off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        cov_loss = off_diag_sq / D_v
        return var_loss + cov_weight * cov_loss

    dump = os.path.join(folder, 'params-ijepa.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method('spawn')
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}')
    if rank > 0:
        logger.setLevel(logging.ERROR)

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    save_path = os.path.join(folder, f'{tag}' + '-ep{epoch}.pth.tar')
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_path = None
    if load_model:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path

    # -- make csv_logger
    csv_logger = CSVLogger(log_file,
                           ('%d', 'epoch'),
                           ('%d', 'itr'),
                           ('%.5f', 'loss'),
                           ('%.5f', 'mask-A'),
                           ('%.5f', 'mask-B'),
                           ('%d', 'time (ms)'),
                           ('%.5f', 'pred_loss'),
                           ('%.5f', 'jvp_loss'),
                           ('%.5f', 'vic_loss'),
                           ('%.5f', 'lwm_loss'),
                           ('%.4f', 'lwm_ratio'))

    # -- init model
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name)
    target_encoder = copy.deepcopy(encoder)

    # -- make data transforms
    mask_collator = MBMaskCollator(
        input_size=crop_size,
        patch_size=patch_size,
        pred_mask_scale=pred_mask_scale,
        enc_mask_scale=enc_mask_scale,
        aspect_ratio=aspect_ratio,
        nenc=num_enc_masks,
        npred=num_pred_masks,
        allow_overlap=allow_overlap,
        min_keep=min_keep)

    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=crop_scale,
        gaussian_blur=use_gaussian_blur,
        horizontal_flip=use_horizontal_flip,
        color_distortion=use_color_distortion,
        color_jitter=color_jitter)

    # -- init data-loaders/samplers
    _, unsupervised_loader, unsupervised_sampler = make_imagenet1k(
            transform=transform,
            batch_size=batch_size,
            collator=mask_collator,
            pin_mem=pin_mem,
            training=True,
            num_workers=num_workers,
            world_size=world_size,
            rank=rank,
            root_path=root_path,
            image_folder=image_folder,
            copy_data=copy_data,
            drop_last=True)
    ipe = len(unsupervised_loader)

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16)
    encoder = DistributedDataParallel(encoder, static_graph=True)
    predictor = DistributedDataParallel(predictor, static_graph=True)
    target_encoder = DistributedDataParallel(target_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- momentum schedule
    momentum_scheduler = (ema[0] + i*(ema[1]-ema[0])/(ipe*num_epochs*ipe_scale)
                          for i in range(int(ipe*num_epochs*ipe_scale)+1))

    start_epoch = 0
    # -- load training checkpoint
    if load_model:
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            device=device,
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler)
        for _ in range(start_epoch*ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            mask_collator.step()

    def save_checkpoint(epoch):
        save_dict = {
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(),
            'epoch': epoch,
            'loss': loss_meter.avg,
            'batch_size': batch_size,
            'world_size': world_size,
            'lr': lr
        }
        if rank == 0:
            torch.save(save_dict, latest_path)
            if (epoch + 1) % checkpoint_freq == 0:
                torch.save(save_dict, save_path.format(epoch=f'{epoch + 1}'))

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info('Epoch %d' % (epoch + 1))

        # -- update distributed-data-loader epoch
        unsupervised_sampler.set_epoch(epoch)

        loss_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_meter = AverageMeter()

        for itr, (udata, masks_enc, masks_pred) in enumerate(unsupervised_loader):

            def load_imgs():
                # -- unsupervised imgs
                imgs = udata[0].to(device, non_blocking=True)
                masks_1 = [u.to(device, non_blocking=True) for u in masks_enc]
                masks_2 = [u.to(device, non_blocking=True) for u in masks_pred]
                return (imgs, masks_1, masks_2)
            imgs, masks_enc, masks_pred = load_imgs()
            maskA_meter.update(len(masks_enc[0][0]))
            maskB_meter.update(len(masks_pred[0][0]))

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                # --

                def forward_target():
                    with torch.no_grad():
                        h_raw = target_encoder(imgs)
                        h_norm = F.layer_norm(h_raw, (h_raw.size(-1),))  # normalize over feature-dim
                        h_pool = h_norm.mean(dim=1)  # [B, D] semantic features for full batch
                        B = len(h_norm)
                        # -- create targets (masked regions of h)
                        h = apply_masks(h_norm, masks_pred)
                        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                        return h, h_pool, h_raw, h_norm

                def forward_context():
                    z_enc = encoder(imgs, masks_enc)
                    z = predictor(z_enc, masks_enc, masks_pred)
                    return z, z_enc

                def loss_fn(z, h):
                    loss = F.smooth_l1_loss(z, h)
                    loss = AllReduce.apply(loss)
                    return loss

                # Step 1. Forward
                jvp_loss_val = 0.0
                vic_loss_val = 0.0
                lwm_loss_val = 0.0
                lwm_ratio_val = 0.0
                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):
                    h, h_pool, h_raw, h_norm_full = forward_target()
                    z, z_enc = forward_context()
                    pred_loss = loss_fn(z, h)
                    loss = pred_loss

                    # --- Idea 3: Self-Contained Latent World-Model JVP (Zero extra Encoder fwd!) ---
                    if use_lwm and (epoch >= lwm_warmup) and (itr % lwm_every == 0):
                        bs_l = min(lwm_bs, imgs.size(0))
                        m_enc = masks_enc[0][:bs_l]
                        m_pred = masks_pred[0][:bs_l]
                        with torch.no_grad():
                            # Semantic nearest neighbor in full batch (B=64)
                            hp = F.normalize(h_pool.float(), p=2, dim=-1)
                            sim = hp[:bs_l] @ hp.T
                            sim[torch.arange(bs_l, device=sim.device),
                                torch.arange(bs_l, device=sim.device)] = float('-inf')
                            nn_idx = sim.argmax(dim=1)
                            # Spatially aligned context & target features at exact same masks (m_enc, m_pred)
                            s_c_j = apply_masks(h_raw[nn_idx], [m_enc])
                            s_t_i = apply_masks(h_norm_full[:bs_l], [m_pred])
                            s_t_j = apply_masks(h_norm_full[nn_idx], [m_pred])
                            delta_s_t = s_t_j - s_t_i

                        s_c_i = z_enc[:bs_l]  # carries direct 1st-order grad to encoder!
                        delta_s_c = s_c_j - s_c_i
                        raw_pred = predictor.module if hasattr(predictor, 'module') else predictor
                        _, jvp_out = torch.func.jvp(
                            lambda s_in: raw_pred(s_in, [m_enc], [m_pred]),
                            (s_c_i,), (delta_s_c,)
                        )
                        jvp_rms = torch.sqrt((jvp_out.float() ** 2).mean(dim=(1, 2)) + 1e-8)
                        tgt_rms = torch.sqrt((delta_s_t.float() ** 2).mean(dim=(1, 2)) + 1e-8)
                        ratio = jvp_rms / tgt_rms
                        log_ratio = torch.log(ratio.clamp_min(1e-6))
                        lwm_loss = F.relu(log_ratio.abs() - math.log(max(lwm_kappa, 1.01))).pow(2).mean()
                        lwm_loss_val = float(lwm_loss.detach())
                        lwm_ratio_val = float(ratio.detach().mean())
                        loss = loss + lwm_lam * lwm_loss

                    if use_vicreg:
                        z_pool = z_enc[:imgs.size(0)].mean(dim=1)
                        vic_loss = vicreg_var_cov_loss(z_pool, gamma=0.85, cov_weight=0.04)
                        vic_loss_val = float(vic_loss.detach())
                        loss = loss + vicreg_lam * vic_loss

                    if use_jvp and (epoch >= jvp_warmup) and (itr % jvp_every == 0):
                        bs_j = min(jvp_bs, imgs.size(0))
                        x_sub = imgs[:bs_j]
                        with torch.no_grad():
                            h_norm = F.normalize(h_pool.float(), p=2, dim=-1)
                            sim = h_norm[:bs_j] @ h_norm.T
                            sim[torch.arange(bs_j, device=sim.device),
                                torch.arange(bs_j, device=sim.device)] = float('-inf')
                            nn_idx = sim.argmax(dim=1)
                            v = imgs[nn_idx] - x_sub
                            v = F.normalize(v.reshape(bs_j, -1).float(), p=2, dim=-1).reshape_as(x_sub).to(x_sub.dtype)
                        raw_encoder = encoder.module if hasattr(encoder, 'module') else encoder
                        _, jvp_out = torch.func.jvp(
                            lambda x_in: forward_encoder_pre_norm(raw_encoder, x_in),
                            (x_sub,), (v,)
                        )
                        jvp_rms_sq = (jvp_out.float() ** 2).mean(dim=-1)
                        log_j = torch.log(jvp_rms_sq + 1e-6)
                        log_rel = log_j - log_j.mean()
                        log_bound = 2.0 * math.log(max(jvp_kappa, 1.01))
                        jvp_loss = F.relu(log_rel.abs() - log_bound).pow(2).mean()
                        jvp_loss_val = float(jvp_loss.detach())
                        loss = loss + jvp_lam * jvp_loss

                #  Step 2. Backward & step
                if use_bfloat16:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                grad_stats = grad_logger(encoder.named_parameters())
                optimizer.zero_grad()

                # Step 3. momentum update of target encoder
                with torch.no_grad():
                    m = next(momentum_scheduler)
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                        param_k.data.mul_(m).add_((1.-m) * param_q.detach().data)

                return (float(loss), float(pred_loss.detach()), jvp_loss_val, vic_loss_val,
                        lwm_loss_val, lwm_ratio_val, _new_lr, _new_wd, grad_stats)
            (loss, pred_loss_val, jvp_loss_val, vic_loss_val,
             lwm_loss_val, lwm_ratio_val, _new_lr, _new_wd, grad_stats), etime = gpu_timer(train_step)
            loss_meter.update(loss)
            time_meter.update(etime)

            # -- Logging
            def log_stats():
                csv_logger.log(epoch + 1, itr, loss, maskA_meter.val, maskB_meter.val, etime,
                               pred_loss_val, jvp_loss_val, vic_loss_val, lwm_loss_val, lwm_ratio_val)
                if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                    logger.info('[%d, %5d] loss: %.3f '
                                'masks: %.1f %.1f '
                                '[wd: %.2e] [lr: %.2e] '
                                '[mem: %.2e] '
                                '(%.1f ms)'
                                % (epoch + 1, itr,
                                   loss_meter.avg,
                                   maskA_meter.avg,
                                   maskB_meter.avg,
                                   _new_wd,
                                   _new_lr,
                                   torch.cuda.max_memory_allocated() / 1024.**2,
                                   time_meter.avg))

                    if grad_stats is not None:
                        logger.info('[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                                    % (epoch + 1, itr,
                                       grad_stats.first_layer,
                                       grad_stats.last_layer,
                                       grad_stats.min,
                                       grad_stats.max))

            log_stats()

            assert not np.isnan(loss), 'loss is nan'

        # -- Save Checkpoint after every epoch
        logger.info('avg. loss %.3f' % loss_meter.avg)
        save_checkpoint(epoch+1)


if __name__ == "__main__":
    main()
