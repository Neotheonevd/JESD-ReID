"""Measure held-sensor identity agreement at fixed gallery camera."""
import numpy as np


def camera_matched_identity_gap(similarity, ids, cameras):
    """Weight each eligible gallery camera equally, then each negative identity equally."""
    ids, cameras = np.asarray(ids), np.asarray(cameras)
    if similarity.shape != (len(ids), len(ids)) or cameras.shape != ids.shape:
        raise ValueError("Expected paired square similarity and aligned labels.")
    same_capture = np.full(len(ids), np.nan)
    cross_camera = np.full(len(ids), np.nan)
    totals = np.zeros(len(ids), dtype=int)
    for camera in np.unique(cameras):
        gallery = np.flatnonzero(cameras == camera)
        labels, inverse, counts = np.unique(ids[gallery], return_inverse=True, return_counts=True)
        if len(labels) < 2:
            continue
        weights = np.zeros((len(gallery), len(labels)), dtype=similarity.dtype)
        weights[np.arange(len(gallery)), inverse] = 1. / counts[inverse]
        avg = similarity[:, gallery] @ weights
        for col, identity in enumerate(labels):
            q = np.flatnonzero(ids == identity)
            other = (avg[q].sum(1) - avg[q, col]) / (len(labels) - 1)
            local = cameras[q] == camera
            same_capture[q[local]] = similarity[q[local], q[local]] - other[local]
            remote = q[~local]
            cross_camera[remote] = np.nan_to_num(cross_camera[remote]) + avg[remote, col] - other[~local]
            totals[remote] += 1
    active = totals > 0
    cross_camera[active] /= totals[active]
    if not np.isfinite(same_capture).any() or not active.any():
        raise ValueError("The split has no valid within-camera or cross-camera identity comparison.")
    return same_capture, cross_camera
