"""Clean RGBNT100 training with global and final retrieval supervision."""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys
import types

import torch
from torch import nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as transform_functional


repo = Path(sys.argv[sys.argv.index("--repo") + 1]).resolve()
sys.path.insert(0, str(repo))

import modeling
import engine.processor as processor_module
from modeling.coda.token_selection import TokenSelection
from data.datasets import bases as dataset_bases


GLOBAL_LOSS_WEIGHT = float(os.environ.get("RGBNT_GLOBAL_LOSS_WEIGHT", "0.5"))
original_factory = modeling.make_model
original_coda_loss = processor_module._compute_coda_training_loss
original_token_selection_forward = TokenSelection.forward


def token_selection_forward_with_disabled_selection_identity(
    self,
    rgb_patches,
    nir_patches,
    tir_patches,
    rgb_global,
    nir_global,
    tir_global,
):
    """Treat top-k<=0 as disabled selection and preserve every modal token."""
    if self.k1 <= 0:
        return rgb_patches, nir_patches, tir_patches
    return original_token_selection_forward(
        self,
        rgb_patches,
        nir_patches,
        tir_patches,
        rgb_global,
        nir_global,
        tir_global,
    )


TokenSelection.forward = token_selection_forward_with_disabled_selection_identity


original_dataset_getitem = dataset_bases.ImageDataset.__getitem__


def synchronized_geometry_getitem(self, index):
    """Share flip/crop geometry across modalities; keep erasing independent."""
    operations = getattr(self.transform, "transforms", ())
    flip = next(
        (item for item in operations
         if isinstance(item, transforms.RandomHorizontalFlip)),
        None,
    )
    crop = next(
        (item for item in operations if isinstance(item, transforms.RandomCrop)),
        None,
    )
    if flip is None or crop is None:
        return original_dataset_getitem(self, index)

    (img_path, pid, camid, trackid,
     rgb_text, nir_text, tir_text) = self.dataset[index]
    images = dataset_bases.read_image(img_path)
    resize = next(item for item in operations
                  if isinstance(item, transforms.Resize))
    pad = next(item for item in operations if isinstance(item, transforms.Pad))
    to_tensor = next(item for item in operations
                     if isinstance(item, transforms.ToTensor))
    normalize = next(item for item in operations
                     if isinstance(item, transforms.Normalize))
    erase = operations[-1]

    images = [resize(image) for image in images]
    if torch.rand(1).item() < flip.p:
        images = [transform_functional.hflip(image) for image in images]
    images = [pad(image) for image in images]
    top, left, height, width = transforms.RandomCrop.get_params(
        images[0], crop.size
    )
    images = [
        transform_functional.crop(image, top, left, height, width)
        for image in images
    ]
    # Geometry is shared. Random erasing is sampled independently per modality
    # to retain robustness to modality-specific local corruption.
    images = [erase(normalize(to_tensor(image))) for image in images]

    rgb_tokens = dataset_bases.tokenize(
        rgb_text, tokenizer=self.tokenizer, text_length=self.text_length,
        truncate=self.truncate,
    )
    nir_tokens = dataset_bases.tokenize(
        nir_text, tokenizer=self.tokenizer, text_length=self.text_length,
        truncate=self.truncate,
    )
    tir_tokens = dataset_bases.tokenize(
        tir_text, tokenizer=self.tokenizer, text_length=self.text_length,
        truncate=self.truncate,
    )
    if isinstance(img_path, str):
        path_name = img_path.split("/")[-1]
    else:
        path_name = img_path[0].split("/")[-1]
    return (images, pid, camid, trackid, path_name,
            rgb_tokens, nir_tokens, tir_tokens)


if os.environ.get("RGBNT_SYNC_GEOMETRY"):
    dataset_bases.ImageDataset.__getitem__ = synchronized_geometry_getitem
    print(
        "[AUGMENTATION] synchronized flip/crop across RGB/NIR/TIR; "
        "independent random erasing",
        flush=True,
    )


def factory(cfg, *args, **kwargs):
    assert cfg.TEST.RE_RANKING == "no"
    if not os.environ.get("ALLOW_FINETUNE"):
        assert not str(getattr(cfg.MODEL, "FINETUNE_PATH", "")).strip()
    model = original_factory(cfg, *args, **kwargs)
    num_class = int(args[0] if args else kwargs["num_class"])

    model.global_aux_bottleneck = nn.BatchNorm1d(1536)
    model.global_aux_bottleneck.bias.requires_grad_(False)
    nn.init.constant_(model.global_aux_bottleneck.weight, 1.0)
    nn.init.constant_(model.global_aux_bottleneck.bias, 0.0)
    model.global_aux_classifier = nn.Linear(1536, num_class, bias=False)
    nn.init.normal_(model.global_aux_classifier.weight, std=0.001)

    original_extract = model._extract_backbone_features

    def extract_with_global(this, *extract_args, **extract_kwargs):
        values = original_extract(*extract_args, **extract_kwargs)
        this._multilevel_global_raw = torch.cat(values[3:6], dim=-1)
        return values

    model._extract_backbone_features = types.MethodType(
        extract_with_global, model)
    original_forward = model.forward

    def forward_with_global(this, *forward_args, **forward_kwargs):
        output = original_forward(*forward_args, **forward_kwargs)
        if this.training:
            raw = this._multilevel_global_raw
            bn = this.global_aux_bottleneck(raw)
            output["global_aux_feature"] = raw
            output["global_aux_score"] = this.global_aux_classifier(bn)
        return output

    model.forward = types.MethodType(forward_with_global, model)
    # FLOPs is logging-only; bypass JIT tracing because this wrapper retains the
    # original bound forward method for eager-mode training.
    model.flops = types.MethodType(lambda this: 0.0, model)
    print(
        "[MULTILEVEL] final ID+triplet plus global ID+triplet; "
        f"global_weight={GLOBAL_LOSS_WEIGHT}; inference unchanged",
        flush=True,
    )
    return model


def multilevel_coda_loss(output, loss_fn, target, target_cam):
    total, reid, auxiliary = original_coda_loss(
        output, loss_fn, target, target_cam)
    global_loss = loss_fn(
        score=output["global_aux_score"],
        feat=output["global_aux_feature"],
        target=target,
        target_cam=target_cam,
    ) * GLOBAL_LOSS_WEIGHT
    output["aux_losses"]["global_reid"] = global_loss
    return total + global_loss, reid + global_loss, auxiliary


modeling.make_model = factory
processor_module._compute_coda_training_loss = multilevel_coda_loss

runpy.run_path(str((repo / "scripts/backbone/run_no_rerank.py" if (repo / "scripts/backbone/run_no_rerank.py").is_file() else repo / "run_no_rerank.py")), run_name="__main__")
