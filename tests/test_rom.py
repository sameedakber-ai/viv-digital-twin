"""Sanity checks: each DL-ROM can overfit a tiny synthetic oscillator."""

import numpy as np
import torch

from vdt.rom.cae_lstm import choose_latent, train_cae
from vdt.rom.data import Scaler
from vdt.rom.pod_lstm import POD, LatentROM
from vdt.rom.training import LSTMDynamics, TrainSet, train_lstm


def oscillator_fields(
    n: int = 240, ny: int = 12, nx: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A travelling wave whose amplitude and phase follow a limit cycle; y = sin(phase)."""
    t = 0.3 * np.arange(n)
    ph = 2 * np.pi * 0.18 * t
    xx, yy = np.meshgrid(np.linspace(0, 6, nx), np.linspace(-2, 2, ny))
    f = np.exp(-(yy**2)) * (
        np.cos(1.1 * xx - ph[:, None, None]) + 0.3 * np.cos(2.2 * xx - 2 * ph[:, None, None])
    )
    mask = np.zeros((ny, nx), bool)
    mask[5:7, :2] = True
    f[:, mask] = 0.0
    return f.astype(np.float32), 0.5 * np.sin(ph), mask


def _train(x: np.ndarray, epochs: int) -> LSTMDynamics:
    m = LSTMDynamics(x.shape[1], 32, 1, 5.0, 1.0)
    ts = TrainSet([x[:200]], [5.0])
    va = TrainSet([x[180:]], [5.0])
    train_lstm(
        m,
        ts,
        va,
        lr=5e-3,
        batch=16,
        tf_epochs=epochs,
        ss_epochs=epochs,
        seq_len=20,
        rollout_max=20,
        warm=10,
        weight_decay=0.0,
        grad_clip=1.0,
        batches_per_epoch=10,
        input_noise=0.0,
        val_every=5,
        val_steps=40,
        seed=0,
    )
    return m


def test_pod_captures_energy_and_round_trips() -> None:
    f, _, mask = oscillator_fields()
    pod = POD.fit(f, mask, 0.999)
    assert pod.r <= 6
    rec = pod.decode(pod.encode(f))
    assert np.abs(rec - f).max() < 0.05


def test_pod_lstm_overfits_oscillator() -> None:
    torch.manual_seed(0)
    f, y, mask = oscillator_fields()
    pod = POD.fit(f, mask, 0.999)
    sc = Scaler.fit(np.column_stack([pod.encode(f), y]))
    x = sc.fwd(np.column_stack([pod.encode(f), y]))
    rom = LatentROM("pod_lstm", pod, sc, _train(x, 30))
    pred = rom.rollout(x[:10], 5.0, 60)
    fp, yp = rom.from_x(pred)
    err = np.linalg.norm(fp - f[10:70]) / np.linalg.norm(f[10:70])
    assert err < 0.2
    assert np.abs(yp - y[10:70]).max() < 0.15


def test_cae_lstm_overfits_oscillator() -> None:
    torch.manual_seed(0)
    f, y, mask = oscillator_fields()
    enc, log = train_cae(f[:200], f[200:], mask, [4, 8], 4, 60, 3e-3, 16, seed=0)
    assert log["val_rel_err"] < 0.25
    z = enc.encode(f)
    sc = Scaler.fit(np.column_stack([z, y]))
    x = sc.fwd(np.column_stack([z, y]))
    rom = LatentROM("cae_lstm", enc, sc, _train(x, 30))
    pred = rom.rollout(x[:10], 5.0, 40)
    _, yp = rom.from_x(pred)
    assert np.abs(yp - y[10:50]).max() < 0.2


def test_choose_latent() -> None:
    assert choose_latent({8: 0.10, 16: 0.098, 32: 0.097}, 0.05) == 8
    assert choose_latent({8: 0.20, 16: 0.10, 32: 0.099}, 0.05) == 16
