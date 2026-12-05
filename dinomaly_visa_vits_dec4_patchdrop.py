import json
import math
import threading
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

try:
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False

warnings.filterwarnings("ignore")


class PatchBlockDropout(nn.Module):
    """
    Modifica 2: Maschera blocchi contigui k x k di patch sulla griglia spaziale 2D (H x W)
    durante il training, preservando separatamente eventuali token di prefisso (CLS + register).
    In inferenza (eval) non esegue alcuna operazione (costo zero).
    """
    def __init__(self, drop_prob=0.2, block_size=2, num_prefix_tokens=0):
        super().__init__()
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob deve essere in [0.0, 1.0), ricevuto {drop_prob}")
        if block_size < 1:
            raise ValueError(f"block_size deve essere >= 1, ricevuto {block_size}")
        self.drop_prob = drop_prob
        self.block_size = block_size
        self.num_prefix_tokens = num_prefix_tokens
        self.prefix_drop = nn.Dropout(drop_prob)

    def forward(self, x):
        # Costo zero in inferenza: in eval() restituisce x intatto
        if not self.training or self.drop_prob == 0.0:
            return x

        if self.num_prefix_tokens > 0:
            prefix = self.prefix_drop(x[:, :self.num_prefix_tokens, :])
            spatial = x[:, self.num_prefix_tokens:, :]
        else:
            prefix = None
            spatial = x

        B, N, C = spatial.shape
        H = W = int(math.isqrt(N))
        assert H * W == N, (
            f"Il numero di token spaziali N={N} (totale={x.shape[1]}, "
            f"prefix={self.num_prefix_tokens}) deve formare una griglia quadrata HxW."
        )

        # Probabilita' di campionare il centro di un blocco k x k
        gamma = self.drop_prob / (self.block_size ** 2)
        mask_seed = (torch.rand(B, 1, H, W, device=spatial.device) < gamma).float()

        # Espande ogni punto campionato in un blocco contiguo block_size x block_size
        if self.block_size > 1:
            pad = self.block_size // 2
            block_mask = F.max_pool2d(
                mask_seed, kernel_size=self.block_size, stride=1, padding=pad
            )
            block_mask = block_mask[:, :, :H, :W]  # garantisce esattamente H x W
        else:
            block_mask = mask_seed

        # 1 = patch mantenuto, 0 = patch mascherato
        keep_mask = 1.0 - block_mask
        keep_mask = keep_mask.flatten(2).transpose(1, 2)  # (B, N, 1)

        # Riscala per campione per mantenere invariata la magnitudo media tra training e inferenza
        scale = N / keep_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        spatial = spatial * keep_mask * scale

        if prefix is not None:
            return torch.cat([prefix, spatial], dim=1)
        return spatial


class bMlpPatchDrop(nn.Module):
    """
    Bottleneck allineato al bMlp originale di models/vision_transformer.py:
    sostituisce il dropout di ingresso con PatchBlockDropout e mantiene invariati
    i due dropout interni dell'MLP (dopo act e dopo fc2).
    """
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.2, block_size=2, num_prefix_tokens=0, grad=1.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.patch_drop = PatchBlockDropout(
            drop_prob=drop, block_size=block_size, num_prefix_tokens=num_prefix_tokens
        )
        self.drop = nn.Dropout(drop)
        self.grad = grad

    def forward(self, x):
        x = self.patch_drop(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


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
    Campiona in background la potenza istantanea della GPU via pynvml e integra
    l'energia (J / Wh) distinguendo tra fase di training e fase di valutazione.
    """
    def __init__(self, device_index=0, interval=0.5):
        self.device_index = _resolve_nvml_index(device_index)
        self.interval = max(0.1, float(interval))
        self.available = False
        self.gpu_name = "N/A"
        self.handle = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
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
            # Verifica immediata che il sensore di potenza sia supportato
            p_w = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            self._last_power_w = p_w
            self.peak_power_w = p_w
            self._last_time = time.perf_counter()
            self.available = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
            return True
        except Exception:
            self.available = False
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            return False

    def _sample_once(self):
        now = time.perf_counter()
        try:
            power_w = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        except Exception:
            return
        with self._lock:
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

    def _poll_loop(self):
        while not self._stop_event.wait(self.interval):
            self._sample_once()

    def set_phase(self, phase):
        if not self.available or phase not in self.phase_energy_j:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._sample_once()
        with self._lock:
            self._phase = phase

    def current_power_w(self):
        with self._lock:
            return self._last_power_w

    def stop(self):
        if not self.available:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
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


def start_codecarbon_tracker(project_name, output_dir, country_iso_code=None):
    """Avvia CodeCarbon (online con fallback automatico a offline se necessario)."""
    if not HAS_CODECARBON:
        return None, "disabled (codecarbon non installato)"
    os.makedirs(output_dir, exist_ok=True)
    common_kwargs = dict(
        project_name=project_name,
        output_dir=output_dir,
        output_file="codecarbon_emissions.csv",
        measure_power_secs=5,
        save_to_file=True,
        log_level="error",
    )
    if country_iso_code:
        try:
            tracker = OfflineEmissionsTracker(country_iso_code=country_iso_code, **common_kwargs)
            tracker.start()
            return tracker, f"offline ({country_iso_code})"
        except Exception as e:
            return None, f"errore offline ({e})"

    try:
        tracker = EmissionsTracker(**common_kwargs)
        tracker.start()
        return tracker, "online"
    except Exception:
        try:
            tracker = OfflineEmissionsTracker(country_iso_code="ITA", **common_kwargs)
            tracker.start()
            return tracker, "offline fallback (ITA)"
        except Exception as e:
            return None, f"errore ({e})"


def stop_codecarbon_tracker(tracker):
    """Arresta CodeCarbon e restituisce un dizionario pulito con energia e gCO2eq."""
    if tracker is None:
        return None
    try:
        emissions_kg = tracker.stop()
        data = getattr(tracker, "final_emissions_data", None)
        total_kwh = getattr(data, "energy_consumed", None)
        gpu_kwh = getattr(data, "gpu_energy", None)
        cpu_kwh = getattr(data, "cpu_energy", None)
        ram_kwh = getattr(data, "ram_energy", None)
        country = getattr(data, "country_name", None)
        iso = getattr(data, "country_iso_code", None)
        return {
            "emissions_g_co2eq": round(emissions_kg * 1000.0, 4) if emissions_kg is not None else None,
            "total_wh": round(total_kwh * 1000.0, 4) if total_kwh is not None else None,
            "gpu_wh": round(gpu_kwh * 1000.0, 4) if gpu_kwh is not None else None,
            "cpu_wh_est": round(cpu_kwh * 1000.0, 4) if cpu_kwh is not None else None,
            "ram_wh_est": round(ram_kwh * 1000.0, 4) if ram_kwh is not None else None,
            "country": country,
            "country_iso_code": iso,
        }
    except Exception as e:
        return {"error": str(e)}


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

    num_workers = min(8, os.cpu_count() or 2)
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

    # Modifica 1: Encoder ViT-S/14 (embed_dim=384, num_heads=6)
    encoder_name = 'dinov2reg_vit_small_14'

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    # Modifica 1: Decoder asimmetrico a 4 blocchi raggruppati in 2 gruppi da 2
    fuse_layer_decoder = [[0, 1], [2, 3]]

    encoder = vit_encoder.load(encoder_name)
    num_prefix_tokens = 1 + getattr(encoder, 'num_register_tokens', 0)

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

    # Modifica 2: Bottleneck con PatchBlockDropout configurabile da terminale
    bottleneck.append(
        bMlpPatchDrop(
            embed_dim,
            embed_dim * 4,
            embed_dim,
            drop=args.drop_prob,
            block_size=args.block_size,
            num_prefix_tokens=num_prefix_tokens
        )
    )
    bottleneck = nn.ModuleList(bottleneck)

    # Modifica 1: 4 blocchi decoder invece di 8
    for i in range(4):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                       attn=LinearAttention2)
        decoder.append(blk)
    decoder = nn.ModuleList(decoder)

    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=target_layers,
                   mask_neighbor_size=0, fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder)
    model = model.to(device)
    trainable = nn.ModuleList([bottleneck, decoder])

    tot_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in trainable.parameters()) / 1e6
    print_fn(
        f"Modifica 2 | block_size(k)={args.block_size} | drop_prob={args.drop_prob} | "
        f"prefix_tokens={num_prefix_tokens} | save_name={args.save_name}"
    )
    print_fn(f"Parametri totali: {tot_params:.2f}M | Allenabili: {train_params:.2f}M")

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

    # --- Avvio monitoraggio energetico (pynvml + CodeCarbon) ---
    gpu_monitor = None
    cc_tracker = None
    if not args.disable_energy:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            gpu_monitor = GPUEnergyMonitor(
                device_index=torch.cuda.current_device(),
                interval=args.energy_interval
            )
            if gpu_monitor.start():
                print_fn(
                    f"[Energy] pynvml attivo su {gpu_monitor.gpu_name} "
                    f"(campionamento ogni {args.energy_interval}s)"
                )
            else:
                print_fn("[Energy] pynvml non disponibile o sensore potenza non supportato.")

        cc_tracker, cc_status = start_codecarbon_tracker(
            project_name=args.save_name,
            output_dir=save_path,
            country_iso_code=args.country_iso_code
        )
        print_fn(f"[Energy] CodeCarbon: {cc_status}")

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

                if (it + 1) % 5000 == 0:
                    if gpu_monitor is not None:
                        gpu_monitor.set_phase("eval")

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
        # --- Chiusura sicura tracker e salvataggio report energetico ---
        if not args.disable_energy:
            total_wall_s = time.time() - start_time
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                if torch.cuda.is_available() else 0.0
            )
            gpu_stats = gpu_monitor.stop() if gpu_monitor is not None else None
            cc_stats = stop_codecarbon_tracker(cc_tracker)

            images_processed = it * batch_size
            summary = {
                "save_name": args.save_name,
                "completed": completed,
                "iterations_done": it,
                "train_images_processed": images_processed,
                "block_size": args.block_size,
                "drop_prob": args.drop_prob,
                "total_params_m": round(tot_params, 2),
                "trainable_params_m": round(train_params, 2),
                "wall_time_min": round(total_wall_s / 60.0, 2),
                "peak_vram_mb": peak_vram_mb,
                "pynvml_gpu": gpu_stats,
                "codecarbon": cc_stats,
            }

            if gpu_stats is not None and images_processed > 0:
                gpu_stats["gpu_train_mj_per_img"] = round(
                    (gpu_stats["gpu_train_j"] * 1000.0) / images_processed, 3
                )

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
            if cc_stats is not None and "error" not in cc_stats:
                print_fn(
                    f"[CodeCarbon] Energia tot. stimata: {cc_stats['total_wh']} Wh "
                    f"(GPU: {cc_stats['gpu_wh']} Wh, CPU est.: {cc_stats['cpu_wh_est']} Wh, RAM est.: {cc_stats['ram_wh_est']} Wh) | "
                    f"Emissioni: {cc_stats['emissions_g_co2eq']} gCO2eq ({cc_stats['country']})"
                )
            elif cc_stats is not None:
                print_fn(f"[CodeCarbon] Errore nella lettura finale: {cc_stats['error']}")

            summary_file = os.path.join(save_path, "energy_summary.json")
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print_fn(f"[Energy] Report salvato in: {summary_file}")
            print_fn("=====================================================")

    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dinomaly VisA - Modifica 2 (ViT-S/14 + Dec4 + PatchBlockDropout + Energy)')
    parser.add_argument('--data_path', type=str, default='../VisA_pytorch/1cls')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default=None,
                        help='Nome cartella output (se omesso, generato da block_size e drop_prob)')
    parser.add_argument('--block_size', '-k', type=int, default=2,
                        help='Dimensione k del blocco k x k di patch da mascherare (default: 2)')
    parser.add_argument('--drop_prob', type=float, default=0.2,
                        help='Probabilita di dropout nel bottleneck (default: 0.2)')
    parser.add_argument('--energy_interval', type=float, default=0.5,
                        help='Intervallo di campionamento pynvml in secondi (default: 0.5)')
    parser.add_argument('--country_iso_code', type=str, default=None,
                        help='Codice ISO-3 opzionale per CodeCarbon offline (es. ITA)')
    parser.add_argument('--disable_energy', action='store_true',
                        help='Disabilita il monitoraggio energetico (pynvml + CodeCarbon)')
    args = parser.parse_args()

    if args.save_name is None:
        p_tag = str(args.drop_prob).replace('.', '')
        args.save_name = f'visa_mod2_vits_dec4_patchdrop_k{args.block_size}_p{p_tag}'

    item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(device)

    train(item_list)