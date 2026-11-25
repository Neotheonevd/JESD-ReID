"""Visualization utilities for CODA training diagnostics."""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor


class CODAVizCollector:
    """Collect and visualize CODA module diagnostics during training."""

    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.gate_history: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        self.gate_samples: Dict[str, List[np.ndarray]] = defaultdict(list)
        self.current_epoch = 0

    def reset_epoch(self):
        self.current_epoch += 1

    def record_allocation(
        self,
        modality: str,
        gate: Tensor,
        statistics: Dict[str, Tensor],
    ):
        """Record allocation gate statistics for one modality."""
        stats = {}
        for key, val in statistics.items():
            stats[key] = float(val.detach().cpu().item())

        self.gate_history[modality].append(stats)

        gate_np = gate.detach().cpu().float().numpy().flatten()
        if gate_np.size > 1000:
            gate_np = np.random.choice(gate_np, size=1000, replace=False)
        self.gate_samples[modality].append(gate_np)

    def record_moe(self, routing_weights, statistics):
        """MoE recording stub — MoE visualizations are currently disabled."""
        pass

    def plot_and_save(self, epoch: int):
        """Generate and save diagnostic plots for the current epoch."""
        # Always plot gate trend to track if allocation is learning
        self._plot_allocation_gate_trend(epoch)

        # Gate distribution only every 10 epochs to reduce clutter
        if epoch == 1 or epoch % 10 == 0:
            self._plot_allocation_gate_dist(epoch)

        plt.close('all')

    def _plot_allocation_gate_dist(self, epoch: int):
        """Plot gate value distribution for each modality."""
        modalities = ['rgb', 'nir', 'tir']
        if not any(self.gate_samples[m] for m in modalities):
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        colors = {'rgb': '#E74C3C', 'nir': '#2ECC71', 'tir': '#3498DB'}

        for i, mod in enumerate(modalities):
            ax = axes[i]
            samples = self.gate_samples[mod]
            if not samples:
                ax.set_title(f'{mod.upper()} Gate (no data)')
                continue

            latest = samples[-1]
            ax.hist(latest, bins=50, range=(0, 1), color=colors[mod],
                    alpha=0.7, edgecolor='white', linewidth=0.5)
            ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='0.5')
            ax.set_title(f'{mod.upper()} Gate Distribution (Epoch {epoch})')
            ax.set_xlabel('Gate Value')
            ax.set_ylabel('Count')
            ax.set_xlim(0, 1)
            ax.legend(fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.save_dir, f'gate_distribution_epoch_{epoch:03d}.png')
        fig.savefig(path, dpi=100, bbox_inches='tight')
        plt.close(fig)

    def _plot_allocation_gate_trend(self, epoch: int):
        """Plot gate mean/std trend over epochs."""
        modalities = ['rgb', 'nir', 'tir']
        if not any(len(self.gate_history[m]) > 0 for m in modalities):
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        colors = {'rgb': '#E74C3C', 'nir': '#2ECC71', 'tir': '#3498DB'}

        # Gate mean trend
        ax = axes[0]
        for mod in modalities:
            history = self.gate_history[mod]
            if not history:
                continue
            epochs = list(range(1, len(history) + 1))
            means = [h.get('gate_mean', 0) for h in history]
            ax.plot(epochs, means, 'o-', color=colors[mod], label=f'{mod.upper()}',
                    markersize=3, linewidth=1.5)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title('Gate Mean over Epochs')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Gate Mean')
        ax.legend(fontsize=8)

        # Gate std trend
        ax = axes[1]
        for mod in modalities:
            history = self.gate_history[mod]
            if not history:
                continue
            epochs = list(range(1, len(history) + 1))
            stds = [h.get('gate_std', 0) for h in history]
            ax.plot(epochs, stds, 'o-', color=colors[mod], label=f'{mod.upper()}',
                    markersize=3, linewidth=1.5)
        ax.set_title('Gate Std over Epochs (higher = more specialization)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Gate Std')
        ax.legend(fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.save_dir, f'gate_trend_epoch_{epoch:03d}.png')
        fig.savefig(path, dpi=100, bbox_inches='tight')
        plt.close(fig)


_viz_collector: Optional[CODAVizCollector] = None


def get_viz_collector(save_dir: str = './logs/visualization') -> CODAVizCollector:
    global _viz_collector
    if _viz_collector is None or _viz_collector.save_dir != save_dir:
        _viz_collector = CODAVizCollector(save_dir)
    return _viz_collector
