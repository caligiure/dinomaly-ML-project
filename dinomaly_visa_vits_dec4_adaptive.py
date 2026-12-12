import json
import math
import torch
import torch.nn as nn
from dataset import get_data_transforms, get_strong_transforms
from torchvision.datasets import ImageFolder
import numpy as np
import random
import os
import time
from torch.utils.data import DataLoader, ConcatDataset

from models.uad import ViTill, ViTillv2
from models import vit_encoder
from torch.nn.init import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, Attention, LinearAttention, \
    LinearAttention2
from dataset import MVTecDataset
import torch.backends.cudnn as cudnn
import argparse
from utils import evaluation_batch, global_cosine_hm_percent, global_cosine, \
    regional_cosine_hm, WarmCosineScheduler
from torch.nn import functional as F
from functools import partial
from ptflops import get_model_complexity_info
from optimizers import StableAdamW
import warnings
import copy
import logging
from sklearn.metrics import roc_auc_score, average_precision_score
import itertools

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False

warnings.filterwarnings("ignore")


class AdaptiveFusionModule(nn.Module):
    """
    Modifica 3 (Adaptive Loose Reconstruction - Opzione B):
    Sostituisce la media aritmetica fissa con pesi apprendibili normalizzati via Softmax:
      - 'both' (default, Opzione B): fusione input bottleneck (8 layer DINOv2) + gruppi decoder
      - 'decoder' (Opzione A): solo gruppi di output del decoder
      - 'bottleneck': solo fusione input bottleneck
    La fusione target dell'encoder (en) resta sempre fissa per prevenire target collapse.
    Tutti i logit sono inizializzati a 0.0 -> all'iterazione 0 la Softmax equivale alla media fissa.
    """
    def __init__(self, num_encoder_layers, fuse_layer_decoder, adaptive_scope='both'):
        super().__init__()
        if adaptive_scope not in ('both', 'decoder', 'bottleneck'):
            raise ValueError(
                f"adaptive_scope non valido: '{adaptive_scope}'. "
                "Valori ammessi: 'both', 'decoder', 'bottleneck'."
            )
        self.adaptive_scope = adaptive_scope
        self.use_bottleneck_weights = adaptive_scope in ('both', 'bottleneck')
        self.use_decoder_weights = adaptive_scope in ('both', 'decoder')

        if self.use_bottleneck_weights:
            self.bottleneck_logits = nn.Parameter(torch.zeros(num_encoder_layers))
        else:
            self.bottleneck_logits = None

        if self.use_decoder_weights:
            self.decoder_logits = nn.ParameterList([
                nn.Parameter(torch.zeros(len(idxs))) for idxs in fuse_layer_decoder
            ])
        else:
            self.decoder_logits = None

    def fuse_bottleneck(self, feat_list):
        stacked = torch.stack(feat_list, dim=1)  # (B, K, L, C)
        if self.bottleneck_logits is None:
            return stacked.mean(dim=1)
        weights = F.softmax(self.bottleneck_logits, dim=0)
        return (stacked * weights.view(1, -1, 1, 1)).sum(dim=1)

    def fuse_decoder_group(self, group_idx, feat_list):
        stacked = torch.stack(feat_list, dim=1)  # (B, K_g, L, C)
        if self.decoder_logits is None:
            return stacked.mean(dim=1)
        weights = F.softmax(self.decoder_logits[group_idx], dim=0)
        return (stacked * weights.view(1, -1, 1, 1)).sum(dim=1)

    @torch.no_grad()
    def get_weights_snapshot(self, target_layers, fuse_layer_encoder, fuse_layer_decoder, num_decoder_blocks):
        snapshot = {"adaptive_scope": self.adaptive_scope}

        if self.bottleneck_logits is not None:
            bn_w = F.softmax(self.bottleneck_logits.detach().float(), dim=0).cpu().tolist()
            bn_l = self.bottleneck_logits.detach().float().cpu().tolist()
            layer_weights = {f"enc_L{layer_id}": round(w, 6) for layer_id, w in zip(target_layers, bn_w)}
            layer_logits = {f"enc_L{layer_id}": round(lg, 6) for layer_id, lg in zip(target_layers, bn_l)}
            group_sums = {}
            for g_idx, idxs in enumerate(fuse_layer_encoder):
                label = "low_layers_sum" if g_idx == 0 else ("high_layers_sum" if g_idx == 1 else f"group{g_idx}_sum")
                group_sums[label] = round(sum(bn_w[i] for i in idxs), 6)
            snapshot["bottleneck_input"] = {
                "weights": layer_weights,
                "logits": layer_logits,
                "group_sums": group_sums,
            }
        else:
            snapshot["bottleneck_input"] = None

        if self.decoder_logits is not None:
            dec_groups = {}
            for g_idx, idxs in enumerate(fuse_layer_decoder):
                w_vec = F.softmax(self.decoder_logits[g_idx].detach().float(), dim=0).cpu().tolist()
                l_vec = self.decoder_logits[g_idx].detach().float().cpu().tolist()
                # Nota: in ViTill.forward de_list viene invertita (de_list = de_list[::-1]),
                # quindi idx=0 corrisponde all'ultimo blocco del decoder (blk_{N-1}).
                group_name = (
                    f"group{g_idx}_low_detail" if g_idx == 0 else
                    (f"group{g_idx}_high_context" if g_idx == 1 else f"group{g_idx}")
                )
                w_map = {}
                l_map = {}
                for pos, w, lg in zip(idxs, w_vec, l_vec):
                    orig_blk = (num_decoder_blocks - 1) - pos
                    key = f"dec_blk{orig_blk}_rev{pos}"
                    w_map[key] = round(w, 6)
                    l_map[key] = round(lg, 6)
                dec_groups[group_name] = {
                    "weights": w_map,
                    "logits": l_map,
                }
            snapshot["decoder_groups"] = dec_groups
        else:
            snapshot["decoder_groups"] = None

        return snapshot


class AdaptiveViTill(ViTill):
    """
    Sottoclasse di ViTill (models/uad.py) con Adaptive Loose Reconstruction.
    Mantiene invariata la firma di ritorno (en, de) per piena compatibilita'
    con global_cosine_hm_percent ed evaluation_batch.
    """
    def __init__(
            self,
            encoder,
            bottleneck,
            decoder,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
            fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
            fuse_layer_decoder=[[0, 1], [2, 3]],
            mask_neighbor_size=0,
            remove_class_token=False,
            encoder_require_grad_layer=[],
            adaptive_scope='both',
    ) -> None:
        super().__init__(
            encoder=encoder,
            bottleneck=bottleneck,
            decoder=decoder,
            target_layers=target_layers,
            fuse_layer_encoder=fuse_layer_encoder,
            fuse_layer_decoder=fuse_layer_decoder,
            mask_neighbor_size=mask_neighbor_size,
            remove_class_token=remove_class_token,
            encoder_require_grad_layer=encoder_require_grad_layer,
        )
        self.adaptive_fusion = AdaptiveFusionModule(
            num_encoder_layers=len(target_layers),
            fuse_layer_decoder=fuse_layer_decoder,
            adaptive_scope=adaptive_scope,
        )

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                    x = blk(x)
                else:
                    with torch.no_grad():
                        x = blk(x)
            else:
                continue
            if i in self.target_layers:
                en_list.append(x)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_list]

        # Modifica 3 (Opzione B): fusione adattiva degli 8 layer encoder in ingresso al bottleneck
        x = self.adaptive_fusion.fuse_bottleneck(en_list)
        for i, blk in enumerate(self.bottleneck):
            x = blk(x)

        if self.mask_neighbor_size > 0:
            attn_mask = self.generate_mask(side, x.device)
        else:
            attn_mask = None

        de_list = []
        for i, blk in enumerate(self.decoder):
            x = blk(x, attn_mask=attn_mask)
            de_list.append(x)
        de_list = de_list[::-1]

        # Target encoder (en): media fissa per evitare target collapse
        en = [self.fuse_feature([en_list[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        # Output decoder (de): fusione adattiva con pesi Softmax per ciascun gruppo
        de = [
            self.adaptive_fusion.fuse_decoder_group(g_idx, [de_list[idx] for idx in idxs])
            for g_idx, idxs in enumerate(self.fuse_layer_decoder)
        ]

        if not self.remove_class_token:
            en = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en]
            de = [d[:, 1 + self.encoder.num_register_tokens:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]
        return en, de

    def get_adaptive_weights_snapshot(self):
        return self.adaptive_fusion.get_weights_snapshot(
            target_layers=self.target_layers,
            fuse_layer_encoder=self.fuse_layer_encoder,
            fuse_layer_decoder=self.fuse_layer_decoder,
            num_decoder_blocks=len(self.decoder),
        )


def format_adaptive_weights(snapshot, iteration):
    """Formatta i pesi Softmax appresi in righe compatte per il log di training."""
    lines = [f"[Adaptive Weights @ iter {iteration}]"]
    bn = snapshot.get("bottleneck_input")
    if bn is not None:
        w_str = ", ".join(f"{k}:{v:.4f}" for k, v in bn["weights"].items())
        g_str = " | ".join(f"{k}:{v:.4f}" for k, v in bn["group_sums"].items())
        lines.append(f"  Bottleneck input (Softmax): {w_str}")
        lines.append(f"  Bottleneck balance: {g_str}")
    dec = snapshot.get("decoder_groups")
    if dec is not None:
        for g_name, g_data in dec.items():
            w_str = ", ".join(f"{k}:{v:.4f}" for k, v in g_data["weights"].items())
            lines.append(f"  Decoder {g_name}: {w_str}")
    return lines


def _resolve_nvml_index(logical_idx=0):
    """Converte l'indice GPU logico di PyTorch nell'indice fisico NVML."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        parts = [p.strip() for p in visible.split(",") if p.strip()]
        if logical_idx < len(parts) and parts[logical_idx].isdigit():
            return int(parts[logical_idx])
    return logical_idx


class GPUEnergyMonitor:
    """
    Monitor energetico GPU single-thread (senza thread secondari) basato solo su pynvml.
    Campiona periodicamente la potenza istantanea sul thread principale e integra
    l'energia (J / Wh) separando fase di training e fase di valutazione.
    """
    def __init__(self, device_index=0, interval=2.0):
        self.device_index = _resolve_nvml_index(device_index)
        self.interval = max(0.5, float(interval))
        self.available = False
        self.gpu_name = "N/A"
        self.handle = None
        self._phase = "train"
        self._last_time = None
        self._last_power_w = None

        self.phase_energy_j = {"train": 0.0, "eval": 0.0}
        self.phase_time_s = {"train": 0.0, "eval": 0.0}
        self.peak_power_w = 0.0
        self.sample_count = 0

    def start(self):
        if not HAS_PYNVML or not torch.cuda.is_available():
            return False
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            raw_name = pynvml.nvmlDeviceGetName(self.handle)
            self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            p_w = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            self._last_power_w = p_w
            self.peak_power_w = p_w
            self._last_time = time.perf_counter()
            self.sample_count = 1
            self.available = True
            return True
        except Exception:
            self.available = False
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            return False

    def sample(self, force=False):
        if not self.available:
            return
        now = time.perf_counter()
        if not force and (now - self._last_time) < self.interval:
            return
        try:
            power_w = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        except Exception:
            return
        dt = now - self._last_time
        if dt > 0:
            avg_p = 0.5 * (self._last_power_w + power_w) if self._last_power_w is not None else power_w
            self.phase_energy_j[self._phase] += avg_p * dt
            self.phase_time_s[self._phase] += dt
        self._last_time = now
        self._last_power_w = power_w
        if power_w > self.peak_power_w:
            self.peak_power_w = power_w
        self.sample_count += 1

    def set_phase(self, phase):
        if not self.available or phase not in self.phase_energy_j:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.sample(force=True)
        self._phase = phase

    def current_power_w(self):
        return self._last_power_w

    def stop(self):
        if not self.available:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.sample(force=True)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
        self.available = False

        train_j = self.phase_energy_j["train"]
        eval_j = self.phase_energy_j["eval"]
        total_j = train_j + eval_j
        train_s = self.phase_time_s["train"]
        eval_s = self.phase_time_s["eval"]
        total_s = train_s + eval_s

        return {
            "gpu_name": self.gpu_name,
            "samples": self.sample_count,
            "interval_s": self.interval,
            "total_time_s": round(total_s, 2),
            "train_time_s": round(train_s, 2),
            "eval_time_s": round(eval_s, 2),
            "gpu_total_wh": round(total_j / 3600.0, 4),
            "gpu_train_wh": round(train_j / 3600.0, 4),
            "gpu_eval_wh": round(eval_j / 3600.0, 4),
            "gpu_total_j": round(total_j, 2),
            "gpu_train_j": round(train_j, 2),
            "gpu_eval_j": round(eval_j, 2),
            "gpu_avg_power_w": round(total_j / total_s, 2) if total_s > 0 else 0.0,
            "gpu_train_avg_power_w": round(train_j / train_s, 2) if train_s > 0 else 0.0,
            "gpu_eval_avg_power_w": round(eval_j / eval_s, 2) if eval_s > 0 else 0.0,
            "gpu_peak_power_w": round(self.peak_power_w, 2),
        }


def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)

    if not save_path is None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)

    return logger


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def train(item_list):
    setup_seed(1)

    total_iters = 10000
    batch_size = 16
    image_size = 448
    crop_size = 392
    save_path = os.path.join(args.save_dir, args.save_name)
    os.makedirs(save_path, exist_ok=True)

    num_workers = args.num_workers if args.num_workers is not None else min(8, os.cpu_count() or 2)
    test_num_workers = min(4, num_workers)

    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    train_data_list = []
    test_data_list = []
    for i, item in enumerate(item_list):
        train_path = os.path.join(args.data_path, item, 'train')
        test_path = os.path.join(args.data_path, item)

        train_data = ImageFolder(root=train_path, transform=data_transform)
        train_data.classes = item
        train_data.class_to_idx = {item: i}
        train_data.samples = [(sample[0], i) for sample in train_data.samples]

        test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
        train_data_list.append(train_data)
        test_data_list.append(test_data)

    train_data = ConcatDataset(train_data_list)
    train_dataloader = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True
    )

    # Base Modifica 1: Encoder ViT-S/14 (embed_dim=384, num_heads=6) + Decoder asimmetrico a 4 blocchi
    encoder_name = 'dinov2reg_vit_small_14'
    decoder_blocks = 4

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1], [2, 3]]

    encoder = vit_encoder.load(encoder_name)

    if 'small' in encoder_name:
        embed_dim, num_heads = 384, 6
    elif 'base' in encoder_name:
        embed_dim, num_heads = 768, 12
    elif 'large' in encoder_name:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise ValueError("Architecture not in small, base, large.")

    bottleneck = []
    decoder = []

    bottleneck.append(bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2))
    bottleneck = nn.ModuleList(bottleneck)

    for i in range(decoder_blocks):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                       attn=LinearAttention2)
        decoder.append(blk)
    decoder = nn.ModuleList(decoder)

    # Modifica 3: AdaptiveViTill con pesi Softmax apprendibili
    model = AdaptiveViTill(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=target_layers,
        mask_neighbor_size=0,
        fuse_layer_encoder=fuse_layer_encoder,
        fuse_layer_decoder=fuse_layer_decoder,
        adaptive_scope=args.adaptive_scope,
    )
    model = model.to(device)

    # IMPORTANTE: includere model.adaptive_fusion in trainable per ottimizzare i pesi Softmax
    trainable = nn.ModuleList([bottleneck, decoder, model.adaptive_fusion])

    tot_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in trainable.parameters()) / 1e6
    adaptive_params = sum(p.numel() for p in model.adaptive_fusion.parameters())

    print_fn(
        f"Modifica 3 | encoder={encoder_name} | decoder_blocks={decoder_blocks} | "
        f"bottleneck=bMlp(drop=0.2) | adaptive_scope={args.adaptive_scope} | "
        f"adaptive_params={adaptive_params} | save_name={args.save_name}"
    )
    print_fn(f"Parametri totali: {tot_params:.2f}M | Allenabili: {train_params:.2f}M (+{adaptive_params} pesi Softmax)")

    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=total_iters,
                                       warmup_iters=100)

    print_fn('train image number:{} | num_workers:{}'.format(len(train_data), num_workers))

    # Registra lo stato iniziale (iter 0: pesi Softmax perfettamente uniformi)
    weights_history = [
        {"iter": 0, **model.get_adaptive_weights_snapshot()}
    ]

    # --- Avvio monitoraggio energetico (solo pynvml, sincrono sul thread principale) ---
    gpu_monitor = None
    if not args.disable_energy and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu_monitor = GPUEnergyMonitor(
            device_index=torch.cuda.current_device(),
            interval=args.energy_interval
        )
        if gpu_monitor.start():
            print_fn(
                f"[Energy] pynvml attivo (single-thread) su {gpu_monitor.gpu_name} "
                f"| intervallo: {args.energy_interval}s | fattore CO2: {args.carbon_intensity} gCO2eq/kWh"
            )
        else:
            print_fn("[Energy] pynvml non disponibile o sensore potenza non supportato.")

    it = 0
    start_time = time.time()
    completed = False

    try:
        for epoch in range(int(np.ceil(total_iters / len(train_dataloader)))):
            model.train()

            loss_list = []
            for img, label in train_dataloader:
                img = img.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)

                en, de = model(img)
                p_final = 0.9
                p = min(p_final * it / 1000, p_final)
                loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

                if not torch.isfinite(loss):
                    print_fn('ATTENZIONE: loss non finita ({}) a iter {}. Arresto immediato.'.format(loss.item(), it))
                    return

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)

                optimizer.step()
                loss_list.append(loss.item())
                lr_scheduler.step()

                if gpu_monitor is not None:
                    gpu_monitor.sample()

                # Salva snapshot dei pesi Softmax ogni 1000 iterazioni per analisi evolutiva
                if (it + 1) % 1000 == 0:
                    weights_history.append({
                        "iter": it + 1,
                        **model.get_adaptive_weights_snapshot()
                    })

                if (it + 1) % 5000 == 0:
                    if gpu_monitor is not None:
                        gpu_monitor.set_phase("eval")

                    for line in format_adaptive_weights(model.get_adaptive_weights_snapshot(), it + 1):
                        print_fn(line)

                    torch.save(model.state_dict(), os.path.join(save_path, f'model_iter{it+1}.pth'))

                    auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
                    auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []

                    for item, test_data in zip(item_list, test_data_list):
                        test_dataloader = torch.utils.data.DataLoader(
                            test_data,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=test_num_workers,
                            pin_memory=True
                        )
                        results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
                        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results

                        auroc_sp_list.append(auroc_sp)
                        ap_sp_list.append(ap_sp)
                        f1_sp_list.append(f1_sp)
                        auroc_px_list.append(auroc_px)
                        ap_px_list.append(ap_px)
                        f1_px_list.append(f1_px)
                        aupro_px_list.append(aupro_px)

                        print_fn(
                            '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                                item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))

                        if gpu_monitor is not None:
                            gpu_monitor.sample(force=True)

                    print_fn(
                        'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                            np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                            np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)))

                    model.train()
                    if gpu_monitor is not None and (it + 1) < total_iters:
                        gpu_monitor.set_phase("train")

                it += 1
                if it == total_iters:
                    break
                if (it + 1) % 100 == 0:
                    elapsed = time.time() - start_time
                    eta = (elapsed / it) * (total_iters - it)
                    pwr_str = ""
                    if gpu_monitor is not None and gpu_monitor.available:
                        cur_w = gpu_monitor.current_power_w()
                        if cur_w is not None:
                            pwr_str = f" | GPU: {cur_w:.1f}W"
                    print_fn('iter [{}/{}], loss:{:.4f} | elapsed: {:.1f}m | ETA: {:.1f}m{}'.format(
                        it, total_iters, np.mean(loss_list), elapsed / 60, eta / 60, pwr_str))
                    loss_list = []

        torch.save(model.state_dict(), os.path.join(save_path, 'model.pth'))
        completed = True
        print_fn('Training completato in {:.2f} minuti.'.format((time.time() - start_time) / 60))

    finally:
        # --- Salvataggio pesi adattivi appresi (per analisi e grafici in relazione) ---
        final_weights = model.get_adaptive_weights_snapshot()
        weights_payload = {
            "save_name": args.save_name,
            "encoder_name": encoder_name,
            "decoder_blocks": decoder_blocks,
            "adaptive_scope": args.adaptive_scope,
            "adaptive_params": adaptive_params,
            "completed": completed,
            "iterations_done": it,
            "final": final_weights,
            "history": weights_history,
        }
        weights_file = os.path.join(save_path, "adaptive_weights.json")
        with open(weights_file, "w", encoding="utf-8") as f:
            json.dump(weights_payload, f, indent=2, ensure_ascii=False)
        print_fn(f"[Adaptive] Pesi Softmax salvati in: {weights_file}")

        # --- Chiusura sicura tracker e salvataggio report energetico ---
        if not args.disable_energy:
            total_wall_s = time.time() - start_time
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                if torch.cuda.is_available() else 0.0
            )
            gpu_stats = gpu_monitor.stop() if gpu_monitor is not None else None
            images_processed = it * batch_size

            if gpu_stats is not None:
                if images_processed > 0:
                    gpu_stats["gpu_train_mj_per_img"] = round(
                        (gpu_stats["gpu_train_j"] * 1000.0) / images_processed, 3
                    )
                gpu_stats["carbon_intensity_g_per_kwh"] = args.carbon_intensity
                gpu_stats["gpu_total_g_co2eq"] = round(
                    (gpu_stats["gpu_total_wh"] / 1000.0) * args.carbon_intensity, 4
                )
                gpu_stats["gpu_train_g_co2eq"] = round(
                    (gpu_stats["gpu_train_wh"] / 1000.0) * args.carbon_intensity, 4
                )

            summary = {
                "save_name": args.save_name,
                "encoder_name": encoder_name,
                "decoder_blocks": decoder_blocks,
                "drop_prob": 0.2,
                "adaptive_scope": args.adaptive_scope,
                "adaptive_params": adaptive_params,
                "completed": completed,
                "iterations_done": it,
                "train_images_processed": images_processed,
                "total_params_m": round(tot_params, 2),
                "trainable_params_m": round(train_params, 2),
                "wall_time_min": round(total_wall_s / 60.0, 2),
                "peak_vram_mb": peak_vram_mb,
                "pynvml_gpu": gpu_stats,
            }

            print_fn("========== RIEPILOGO ENERGETICO (GREEN ML) ==========")
            print_fn(f"Peak VRAM: {peak_vram_mb:.1f} MB | Iterazioni completate: {it}/{total_iters}")
            if gpu_stats is not None:
                print_fn(
                    f"[pynvml GPU - {gpu_stats['gpu_name']}] "
                    f"Totale: {gpu_stats['gpu_total_wh']:.2f} Wh "
                    f"(Train: {gpu_stats['gpu_train_wh']:.2f} Wh | Eval: {gpu_stats['gpu_eval_wh']:.2f} Wh)"
                )
                print_fn(
                    f"[pynvml GPU] Potenza media: {gpu_stats['gpu_avg_power_w']:.1f} W "
                    f"(Train: {gpu_stats['gpu_train_avg_power_w']:.1f} W | Eval: {gpu_stats['gpu_eval_avg_power_w']:.1f} W | "
                    f"Picco: {gpu_stats['gpu_peak_power_w']:.1f} W) | "
                    f"Energia/img train: {gpu_stats.get('gpu_train_mj_per_img', 0.0):.2f} mJ"
                )
                print_fn(
                    f"[CO2eq GPU @ {args.carbon_intensity} gCO2eq/kWh] "
                    f"Totale: {gpu_stats['gpu_total_g_co2eq']:.2f} gCO2eq "
                    f"(Solo train: {gpu_stats['gpu_train_g_co2eq']:.2f} gCO2eq) | "
                    f"Campioni NVML: {gpu_stats['samples']}"
                )

            summary_file = os.path.join(save_path, "energy_summary.json")
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print_fn(f"[Energy] Report salvato in: {summary_file}")
            print_fn("=====================================================")

    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Dinomaly VisA - Modifica 3 (ViT-S/14 + Decoder 4 blocchi + Adaptive Loose Reconstruction + Energy)'
    )
    parser.add_argument('--data_path', type=str, default='../VisA_pytorch/1cls')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default=None,
                        help='Nome cartella output (se omesso, generato da adaptive_scope)')
    parser.add_argument('--adaptive_scope', type=str, default='both',
                        choices=['both', 'decoder', 'bottleneck'],
                        help="Dove applicare i pesi Softmax: 'both' (Opzione B, default), 'decoder' (Opzione A), 'bottleneck'")
    parser.add_argument('--energy_interval', type=float, default=2.0,
                        help='Intervallo minimo di campionamento pynvml in secondi (default: 2.0)')
    parser.add_argument('--carbon_intensity', type=float, default=257.0,
                        help='Fattore di emissione rete elettrica in gCO2eq/kWh (default: 257.0, Italia)')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Numero worker DataLoader (se omesso, automatico fino a 8)')
    parser.add_argument('--disable_energy', action='store_true',
                        help='Disabilita il monitoraggio energetico pynvml')
    args = parser.parse_args()

    if args.save_name is None:
        args.save_name = f'visa_mod3_vits_dec4_adaptive_{args.adaptive_scope}'

    item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(device)

    train(item_list)