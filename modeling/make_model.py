import torch.nn as nn
from modeling.backbones.vit_pytorch import vit_base_patch16_224, vit_small_patch16_224, \
    deit_small_patch16_224
from modeling.backbones.t2t import t2t_vit_t_24
from fvcore.nn import flop_count
from utils.flops import give_supported_ops
import copy
import os
from modeling.meta_arch import build_transformer, weights_init_classifier, weights_init_kaiming
import torch
import torch.nn.functional as F
from modeling.clip import clip
from modeling.fusion_part.CDA_Module import CDA
from utils.simple_tokenizer import SimpleTokenizer


from modeling.coda import CODAHead



class IDEA(nn.Module):
    def __init__(self, num_classes, cfg, camera_num, view_num, factory):
        super(IDEA, self).__init__()
        if 'vit_base_patch16_224' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = self.feat_dim
        elif 'ViT-B-16' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 512
        self.BACKBONE = build_transformer(num_classes, cfg, camera_num, view_num, factory, feat_dim=self.feat_dim)
        self.num_classes = num_classes
        self.cfg = cfg
        self.num_instance = cfg.DATALOADER.NUM_INSTANCE
        self.camera = camera_num
        self.view = view_num
        self.direct = cfg.MODEL.DIRECT
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.ID_LOSS_TYPE = cfg.MODEL.ID_LOSS_TYPE
        self.image_size = cfg.INPUT.SIZE_TRAIN
        self.miss_type = cfg.TEST.MISS
        self.DA = cfg.MODEL.DA
        self.q_size = cfg.INPUT.SIZE_TRAIN[0] // 16, cfg.INPUT.SIZE_TRAIN[1] // 16
        self.window_size = self.q_size
        self.stride_block = self.q_size
        if self.DA:
            self.CDA = CDA(q_size=self.q_size, window_size=self.q_size, ksize=4,
                                                               stride=2,
                                                               stride_block=self.q_size,
                                                               offset_range_factor=cfg.MODEL.OFF_FAC,
                                                               share=cfg.MODEL.DA_SHARE)
            self.num_region = self.CDA.num_da
            self.visual_classifier = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.visual_classifier.apply(weights_init_classifier)
            self.bottleneck_visual = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_visual.bias.requires_grad_(False)
            self.bottleneck_visual.apply(weights_init_kaiming)

            self.textual_classifier = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.textual_classifier.apply(weights_init_classifier)
            self.bottleneck_textual = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_textual.bias.requires_grad_(False)
            self.bottleneck_textual.apply(weights_init_kaiming)

            print('~~~~~~~~~~~~~~~Using CDA~~~~~~~~~~~~~~~')
        if self.direct:
            self.classifier_v = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.classifier_v.apply(weights_init_classifier)
            self.bottleneck_v = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_v.bias.requires_grad_(False)
            self.bottleneck_v.apply(weights_init_kaiming)

            self.classifier_t = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.classifier_t.apply(weights_init_classifier)
            self.bottleneck_t = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_t.bias.requires_grad_(False)
            self.bottleneck_t.apply(weights_init_kaiming)
        else:
            self.classifier_t_rgb = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_t_rgb.apply(weights_init_classifier)
            self.bottleneck_t_rgb = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_t_rgb.bias.requires_grad_(False)
            self.bottleneck_t_rgb.apply(weights_init_kaiming)

            self.classifier_t_nir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_t_nir.apply(weights_init_classifier)
            self.bottleneck_t_nir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_t_nir.bias.requires_grad_(False)
            self.bottleneck_t_nir.apply(weights_init_kaiming)

            self.classifier_t_tir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_t_tir.apply(weights_init_classifier)
            self.bottleneck_t_tir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_t_tir.bias.requires_grad_(False)
            self.bottleneck_t_tir.apply(weights_init_kaiming)

            self.classifier_v_nir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_nir.apply(weights_init_classifier)
            self.bottleneck_v_nir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_nir.bias.requires_grad_(False)
            self.bottleneck_v_nir.apply(weights_init_kaiming)

            self.classifier_v_tir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_tir.apply(weights_init_classifier)
            self.bottleneck_v_tir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_tir.bias.requires_grad_(False)
            self.bottleneck_v_tir.apply(weights_init_kaiming)

            self.classifier_v_rgb = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_rgb.apply(weights_init_classifier)
            self.bottleneck_v_rgb = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_rgb.bias.requires_grad_(False)
            self.bottleneck_v_rgb.apply(weights_init_kaiming)

        self.tokenizer = SimpleTokenizer()

    def load_param(self, trained_path):
        state_dict = torch.load(trained_path, map_location="cpu")
        print(f"Successfully load ckpt!")
        incompatibleKeys = self.load_state_dict(state_dict, strict=False)
        print(incompatibleKeys)

    def flops(self, shape=(3, 256, 128)):
        if self.image_size[0] != shape[1] or self.image_size[1] != shape[2]:
            shape = (3, self.image_size[0], self.image_size[1])
            # For vehicle reid, the input shape is (3, 128, 256)
        supported_ops = give_supported_ops()
        model = copy.deepcopy(self)
        model.cuda().eval()
        input_r = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_n = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_t = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        cam_label = torch.tensor(0, device=next(model.parameters()).device, dtype=torch.int64)
        input = {"RGB": input_r, "NI": input_n, "TI": input_t, "cam_label": cam_label,
                 'text': {'rgb_text': clip.tokenize('just a test').cuda(),
                          'ni_text': clip.tokenize('just a test').cuda(),
                          'ti_text': clip.tokenize('just a test').cuda()}}
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "The out_proj here is called by the nn.MultiheadAttention, which has been calculated in th .forward(), so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print("For the bottleneck or classifier, it is not calculated during inference, so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "For the Mamba Series, the code implementations are all used with the inner weight instead of directly calling the model, the FLOPs has been calculated with our inner function 'MambaInnerFn_jit', so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        del model, input
        return sum(Gflops.values()) * 1e9

    def forward(self, image, text=None, label=None, cam_label=None, view_label=None, return_pattern=3, img_path=None,
                writer=None, epoch=None):
        if 'cam_label' in image:
            cam_label = image['cam_label']
        if 'text' in image:
            RGB_Text = image['text']['rgb_text']
            NI_Text = image['text']['ni_text']
            TI_Text = image['text']['ti_text']
        else:
            RGB_Text = text['rgb_text']
            NI_Text = text['ni_text']
            TI_Text = text['ti_text']
        real_text_rgb = []
        real_text_nir = []
        real_text_tir = []
        for i in range(len(RGB_Text)):
            real_text_rgb.append(self.tokenizer.decode(RGB_Text[i].tolist()))
            real_text_nir.append(self.tokenizer.decode(NI_Text[i].tolist()))
            real_text_tir.append(self.tokenizer.decode(TI_Text[i].tolist()))
        text_real = {'rgb_text': real_text_rgb, 'ni_text': real_text_nir, 'ti_text': real_text_tir}
        if self.training:
            RGB = image['RGB']
            NI = image['NI']
            TI = image['TI']
            RGB_v_feas, RGB_v_global, RGB_t_feas, RGB_t_global = self.BACKBONE(image=RGB, text=RGB_Text,
                                                                               cam_label=cam_label, label=label,
                                                                               view_label=view_label)
            NI_v_feas, NI_v_global, NI_t_feas, NI_t_global = self.BACKBONE(image=NI, text=NI_Text, cam_label=cam_label,
                                                                           label=label,
                                                                           view_label=view_label)
            TI_v_feas, TI_v_global, TI_t_feas, TI_t_global = self.BACKBONE(image=TI, text=TI_Text, cam_label=cam_label,
                                                                           label=label,
                                                                           view_label=view_label)
            if self.DA:
                boss_fea = torch.stack([RGB_v_global, NI_v_global, TI_v_global, RGB_t_global, NI_t_global, TI_t_global],
                                       dim=1)
                visual, textual = self.CDA(RGB_v_feas, NI_v_feas, TI_v_feas, boss_fea, writer=writer,
                                                             epoch=epoch,
                                                             img_path=img_path)
                score_vv = self.visual_classifier(self.bottleneck_visual(visual))
                score_tt = self.textual_classifier(self.bottleneck_textual(textual))
            if self.direct:
                ori_v = torch.cat([RGB_v_global, NI_v_global, TI_v_global], dim=-1)
                ori_t = torch.cat([RGB_t_global, NI_t_global, TI_t_global], dim=-1)
                score_v = self.classifier_v(self.bottleneck_v(ori_v))
                score_t = self.classifier_t(self.bottleneck_t(ori_t))
                if self.DA:
                    return score_v, ori_v, score_t, ori_t, score_vv, visual, score_tt, textual
                else:
                    return score_v, ori_v, score_t, ori_t
            else:
                score_rgb_t = self.classifier_t_rgb(self.bottleneck_t_rgb(RGB_t_global))
                score_nir_t = self.classifier_t_nir(self.bottleneck_t_nir(NI_t_global))
                score_tir_t = self.classifier_t_tir(self.bottleneck_t_tir(TI_t_global))
                score_rgb_v = self.classifier_v_rgb(self.bottleneck_v_rgb(RGB_v_global))
                score_nir_v = self.classifier_v_nir(self.bottleneck_v_nir(NI_v_global))
                score_tir_v = self.classifier_v_tir(self.bottleneck_v_tir(TI_v_global))
                if self.DA:
                    return score_rgb_v, RGB_v_global, score_nir_v, NI_v_global, score_tir_v, TI_v_global, \
                        score_rgb_t, RGB_t_global, score_nir_t, NI_t_global, score_tir_t, TI_t_global, score_vv, visual, score_tt, textual
                else:
                    return score_rgb_v, RGB_v_global, score_nir_v, NI_v_global, score_tir_v, TI_v_global, \
                        score_rgb_t, RGB_t_global, score_nir_t, NI_t_global, score_tir_t, TI_t_global

        else:
            RGB = image['RGB']
            NI = image['NI']
            TI = image['TI']
            if self.miss_type == 'r':
                RGB = torch.zeros_like(RGB)
            elif self.miss_type == 'n':
                NI = torch.zeros_like(NI)
            elif self.miss_type == 't':
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'rn':
                RGB = torch.zeros_like(RGB)
                NI = torch.zeros_like(NI)
            elif self.miss_type == 'rt':
                RGB = torch.zeros_like(RGB)
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'nt':
                NI = torch.zeros_like(NI)
                TI = torch.zeros_like(TI)

            NI_v_feas, NI_v_global, NI_t_feas, NI_t_global = self.BACKBONE(image=NI, text=NI_Text, cam_label=cam_label,
                                                                           view_label=view_label)
            RGB_v_feas, RGB_v_global, RGB_t_feas, RGB_t_global = self.BACKBONE(image=RGB, text=RGB_Text,
                                                                               cam_label=cam_label,
                                                                               view_label=view_label)
            TI_v_feas, TI_v_global, TI_t_feas, TI_t_global = self.BACKBONE(image=TI, text=TI_Text, cam_label=cam_label,
                                                                           view_label=view_label)
            multi_modal_dict = {"V_RGB": RGB_v_global, "V_NIR": NI_v_global, "V_TIR": TI_v_global,
                                "T_RGB": RGB_t_global, "T_NIR": NI_t_global, "T_TIR": TI_t_global,
                                'LOCAL_v': torch.cat([RGB_v_global, NI_v_global, TI_v_global], dim=-1),
                                'LOCAL_t': torch.cat([RGB_t_global, NI_t_global, TI_t_global], dim=-1),
                                'LOCAL': torch.cat(
                                    [RGB_v_global, NI_v_global, TI_v_global, RGB_t_global, NI_t_global, TI_t_global],
                                    dim=-1)}
            if self.DA:
                boss_fea = torch.stack([RGB_v_global, NI_v_global, TI_v_global, RGB_t_global, NI_t_global, TI_t_global],
                                       dim=1)
                visual, textual = self.CDA(RGB_v_feas, NI_v_feas, TI_v_feas, boss_fea, writer=writer,
                                                             epoch=epoch,
                                                             img_path=img_path, texts=text_real)
                local = torch.cat([visual, textual], dim=-1)
                multi_modal_dict['LOCAL_v'] = visual
                multi_modal_dict['LOCAL_t'] = textual
                multi_modal_dict['LOCAL'] = local
            return multi_modal_dict


class IDEA_woText(nn.Module):
    def __init__(self, num_classes, cfg, camera_num, view_num, factory):
        super(IDEA_woText, self).__init__()
        if 'vit_base_patch16_224' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = self.feat_dim
        elif 'ViT-B-16' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 512
        self.BACKBONE = build_transformer(num_classes, cfg, camera_num, view_num, factory, feat_dim=self.feat_dim)
        self.num_classes = num_classes
        self.cfg = cfg
        self.num_instance = cfg.DATALOADER.NUM_INSTANCE
        self.camera = camera_num
        self.view = view_num
        self.direct = cfg.MODEL.DIRECT
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.ID_LOSS_TYPE = cfg.MODEL.ID_LOSS_TYPE
        self.image_size = cfg.INPUT.SIZE_TRAIN
        self.miss_type = cfg.TEST.MISS
        self.DA = cfg.MODEL.DA
        self.q_size = cfg.INPUT.SIZE_TRAIN[0] // 16, cfg.INPUT.SIZE_TRAIN[1] // 16
        self.window_size = self.q_size
        self.stride_block = self.q_size
        if self.DA:
            self.CDA = CDA(q_size=self.q_size, window_size=self.q_size, ksize=4,
                                                               stride=2,
                                                               stride_block=self.q_size,
                                                               offset_range_factor=cfg.MODEL.OFF_FAC,
                                                               share=cfg.MODEL.DA_SHARE)
            self.num_region = self.CDA.num_da
            self.visual_classifier = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.visual_classifier.apply(weights_init_classifier)
            self.bottleneck_visual = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_visual.bias.requires_grad_(False)
            self.bottleneck_visual.apply(weights_init_kaiming)

            print('~~~~~~~~~~~~~~~Using CDA~~~~~~~~~~~~~~~')
        if self.direct:
            self.classifier_v = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.classifier_v.apply(weights_init_classifier)
            self.bottleneck_v = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck_v.bias.requires_grad_(False)
            self.bottleneck_v.apply(weights_init_kaiming)

        else:
            self.classifier_v_nir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_nir.apply(weights_init_classifier)
            self.bottleneck_v_nir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_nir.bias.requires_grad_(False)
            self.bottleneck_v_nir.apply(weights_init_kaiming)

            self.classifier_v_tir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_tir.apply(weights_init_classifier)
            self.bottleneck_v_tir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_tir.bias.requires_grad_(False)
            self.bottleneck_v_tir.apply(weights_init_kaiming)

            self.classifier_v_rgb = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_rgb.apply(weights_init_classifier)
            self.bottleneck_v_rgb = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_rgb.bias.requires_grad_(False)
            self.bottleneck_v_rgb.apply(weights_init_kaiming)

    def load_param(self, trained_path):
        state_dict = torch.load(trained_path, map_location="cpu")
        print(f"Successfully load ckpt!")
        incompatibleKeys = self.load_state_dict(state_dict, strict=False)
        print(incompatibleKeys)

    def flops(self, shape=(3, 256, 128)):
        if self.image_size[0] != shape[1] or self.image_size[1] != shape[2]:
            shape = (3, self.image_size[0], self.image_size[1])
            # For vehicle reid, the input shape is (3, 128, 256)
        supported_ops = give_supported_ops()
        model = copy.deepcopy(self)
        model.cuda().eval()
        input_r = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_n = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_t = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        cam_label = torch.tensor(0, device=next(model.parameters()).device, dtype=torch.int64)
        input = {"RGB": input_r, "NI": input_n, "TI": input_t, "cam_label": cam_label,
                 'text': {'rgb_text': clip.tokenize('just a test').cuda(),
                          'ni_text': clip.tokenize('just a test').cuda(),
                          'ti_text': clip.tokenize('just a test').cuda()}}
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "The out_proj here is called by the nn.MultiheadAttention, which has been calculated in th .forward(), so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print("For the bottleneck or classifier, it is not calculated during inference, so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "For the Mamba Series, the code implementations are all used with the inner weight instead of directly calling the model, the FLOPs has been calculated with our inner function 'MambaInnerFn_jit', so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        del model, input
        return sum(Gflops.values()) * 1e9


    def forward(self, image, text=None, label=None, cam_label=None, view_label=None, return_pattern=3, img_path=None,
                writer=None, epoch=None):
        if 'cam_label' in image:
            cam_label = image['cam_label']
        RGB_Text = None
        NI_Text = None
        TI_Text = None
        if self.training:
            RGB = image['RGB']
            NI = image['NI']
            TI = image['TI']
            RGB_v_feas, RGB_v_global, RGB_t_feas, RGB_t_global = self.BACKBONE(image=RGB, text=RGB_Text,
                                                                               cam_label=cam_label, label=label,
                                                                               view_label=view_label)
            NI_v_feas, NI_v_global, NI_t_feas, NI_t_global = self.BACKBONE(image=NI, text=NI_Text, cam_label=cam_label,
                                                                           label=label,
                                                                           view_label=view_label)
            TI_v_feas, TI_v_global, TI_t_feas, TI_t_global = self.BACKBONE(image=TI, text=TI_Text, cam_label=cam_label,
                                                                           label=label,
                                                                           view_label=view_label)
            # loss = 0
            if self.DA:
                boss_fea = torch.stack([RGB_v_global, NI_v_global, TI_v_global], dim=1)
                visual, textual = self.CDA(RGB_v_feas, NI_v_feas, TI_v_feas, boss_fea, writer=writer,
                                                             epoch=epoch,
                                                             img_path=img_path)
                score_vv = self.visual_classifier(self.bottleneck_visual(visual))
            if self.direct:
                ori_v = torch.cat([RGB_v_global, NI_v_global, TI_v_global], dim=-1)
                score_v = self.classifier_v(self.bottleneck_v(ori_v))
                if self.DA:
                    return score_v, ori_v, score_vv, visual
                else:
                    return score_v, ori_v
            else:
                score_rgb_v = self.classifier_v_rgb(self.bottleneck_v_rgb(RGB_v_global))
                score_nir_v = self.classifier_v_nir(self.bottleneck_v_nir(NI_v_global))
                score_tir_v = self.classifier_v_tir(self.bottleneck_v_tir(TI_v_global))
                if self.DA:
                    return score_rgb_v, RGB_v_global, score_nir_v, NI_v_global, score_tir_v, TI_v_global, score_vv, visual
                else:
                    return score_rgb_v, RGB_v_global, score_nir_v, NI_v_global, score_tir_v, TI_v_global

        else:
            RGB = image['RGB']
            NI = image['NI']
            TI = image['TI']
            if self.miss_type == 'r':
                RGB = torch.zeros_like(RGB)
            elif self.miss_type == 'n':
                NI = torch.zeros_like(NI)
            elif self.miss_type == 't':
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'rn':
                RGB = torch.zeros_like(RGB)
                NI = torch.zeros_like(NI)
            elif self.miss_type == 'rt':
                RGB = torch.zeros_like(RGB)
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'nt':
                NI = torch.zeros_like(NI)
                TI = torch.zeros_like(TI)

            RGB_v_feas, RGB_v_global, RGB_t_feas, RGB_t_global = self.BACKBONE(image=RGB, text=RGB_Text,
                                                                               cam_label=cam_label,
                                                                               view_label=view_label)
            NI_v_feas, NI_v_global, NI_t_feas, NI_t_global = self.BACKBONE(image=NI, text=NI_Text, cam_label=cam_label,
                                                                           view_label=view_label)
            TI_v_feas, TI_v_global, TI_t_feas, TI_t_global = self.BACKBONE(image=TI, text=TI_Text, cam_label=cam_label,
                                                                           view_label=view_label)

            multi_modal_dict = {"V_RGB": RGB_v_global, "V_NIR": NI_v_global, "V_TIR": TI_v_global,
                                "T_RGB": RGB_t_global, "T_NIR": NI_t_global, "T_TIR": TI_t_global,
                                'LOCAL_v': torch.cat([RGB_v_global, NI_v_global, TI_v_global], dim=-1),
                                'LOCAL_t': torch.cat([RGB_t_global, NI_t_global, TI_t_global], dim=-1),
                                'LOCAL': torch.cat(
                                    [RGB_v_global, NI_v_global, TI_v_global, RGB_t_global, NI_t_global, TI_t_global],
                                    dim=-1)}
            if self.DA:
                boss_fea = torch.stack([RGB_v_global, NI_v_global, TI_v_global], dim=1)
                visual, textual = self.CDA(RGB_v_feas, NI_v_feas, TI_v_feas, boss_fea, writer=writer,
                                                             epoch=epoch,
                                                             img_path=img_path)
                local = torch.cat([visual, textual], dim=-1)
                multi_modal_dict['LOCAL_v'] = visual
                multi_modal_dict['LOCAL_t'] = textual
                multi_modal_dict['LOCAL'] = local
            return multi_modal_dict



class CODA(nn.Module):
    """
    CODA model built on IDEA's CLIP backbone.

    Training output:
        {
            "score": Tensor[B, num_classes],
            "feature": Tensor[B, 1536],
            "bn_feature": Tensor[B, 1536],
            "aux_losses": Dict[str, scalar Tensor],
            "statistics": Dict[str, detached scalar Tensor],
        }

    Inference output:
        {
            "CODA": Tensor[B, 1536]
        }
    """

    def __init__(
        self,
        num_classes,
        cfg,
        camera_num,
        view_num,
        factory,
    ):
        super().__init__()

        if "ViT-B-16" not in cfg.MODEL.TRANSFORMER_TYPE:
            raise ValueError(
                "The current CODA implementation expects "
                "MODEL.TRANSFORMER_TYPE='ViT-B-16'."
            )

        self.cfg = cfg
        self.num_classes = num_classes
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.miss_type = cfg.TEST.MISS
        self.image_size = cfg.INPUT.SIZE_TRAIN

        # IDEA returns both visual patch tokens and visual global
        # descriptors in the 512-dimensional CLIP projection space.
        self.feat_dim = 512

        self.BACKBONE = build_transformer(
            num_classes=num_classes,
            cfg=cfg,
            camera_num=camera_num,
            view_num=view_num,
            factory=factory,
            feat_dim=self.feat_dim,
        )

        self.coda_head = CODAHead(
            cfg=cfg,
            token_dim=512,
            global_dim=512,
        )

        self.feature_dim = self.coda_head.output_dim

        if self.feature_dim != 1536:
            raise ValueError(
                "The current CODA ReID head expects a 1536-dimensional "
                f"feature, but got {self.feature_dim}. "
                "Set CODA.EXPERT_DIM=512."
            )

        self.bottleneck_coda = nn.BatchNorm1d(
            self.feature_dim
        )
        self.bottleneck_coda.bias.requires_grad_(False)
        self.bottleneck_coda.apply(
            weights_init_kaiming
        )

        self.classifier_coda = nn.Linear(
            self.feature_dim,
            self.num_classes,
            bias=False,
        )
        self.classifier_coda.apply(
            weights_init_classifier
        )

        self.common_id_enabled = bool(
            getattr(cfg.CODA, "COMMON_ID_ENABLED", False)
        )
        self.common_id_weight = float(
            getattr(cfg.CODA, "COMMON_ID_WEIGHT", 0.25)
        )
        if self.common_id_enabled:
            # Preserve the exact global RNG state used by the 56.6 path.
            rng_state = torch.get_rng_state()
            self.common_bottleneck = nn.BatchNorm1d(512)
            self.common_bottleneck.bias.requires_grad_(False)
            self.common_bottleneck.apply(weights_init_kaiming)
            self.common_classifier = nn.Linear(
                512, self.num_classes, bias=False
            )
            self.common_classifier.apply(weights_init_classifier)
            self.common_retrieval_projection = nn.Linear(
                512, self.feature_dim, bias=False
            )
            with torch.no_grad():
                self.common_retrieval_projection.weight.zero_()
                identity = torch.eye(512)
                for index in range(3):
                    start = index * 512
                    self.common_retrieval_projection.weight[
                        start:start + 512
                    ].copy_(identity)
            init_gate = float(
                getattr(cfg.CODA, "COMMON_RETRIEVAL_INIT", -4.5951)
            )
            self.common_retrieval_gate = nn.Parameter(
                torch.tensor(init_gate)
            )
            self.common_retrieval_test_gate = float(
                getattr(cfg.CODA, "COMMON_RETRIEVAL_TEST_GATE", -1.0)
            )
            torch.set_rng_state(rng_state)
        self.global_residual_enabled = bool(
            getattr(cfg.CODA, "GLOBAL_RESIDUAL_ENABLED", False)
        )
        self.global_residual_test_gate = float(
            getattr(cfg.CODA, "GLOBAL_RESIDUAL_TEST_GATE", -1.0)
        )
        if self.global_residual_enabled:
            self.global_residual_gate = nn.Parameter(
                torch.tensor(
                    float(
                        getattr(
                            cfg.CODA, "GLOBAL_RESIDUAL_INIT", -4.5951
                        )
                    )
                )
            )
        # Optional low-rank residual refinement.  The zero-initialized output
        # layer makes the adapter an exact identity at insertion time, so a
        # legacy checkpoint starts from precisely its original descriptor.
        self.descriptor_adapter_enabled = bool(
            getattr(cfg.CODA, "DESCRIPTOR_ADAPTER_ENABLED", False)
        )
        if self.descriptor_adapter_enabled:
            adapter_rank = int(
                getattr(cfg.CODA, "DESCRIPTOR_ADAPTER_RANK", 128)
            )
            self.descriptor_adapter = nn.Sequential(
                nn.Linear(self.feature_dim, adapter_rank, bias=False),
                nn.GELU(),
                nn.Linear(adapter_rank, self.feature_dim, bias=False),
            )
            nn.init.kaiming_normal_(self.descriptor_adapter[0].weight)
            nn.init.zeros_(self.descriptor_adapter[2].weight)
        self.local_refiner_enabled = bool(
            getattr(cfg.CODA, "LOCAL_REFINER_ENABLED", False)
        )
        if self.local_refiner_enabled:
            self.local_refiner_stripes = int(
                getattr(cfg.CODA, "LOCAL_REFINER_STRIPES", 4)
            )
            local_rank = int(getattr(cfg.CODA, "LOCAL_REFINER_RANK", 256))
            self.local_id_weight = float(
                getattr(cfg.CODA, "LOCAL_ID_WEIGHT", 0.25)
            )
            self.local_retrieval_scale = float(
                getattr(cfg.CODA, "LOCAL_RETRIEVAL_SCALE", 0.25)
            )
            local_dim = 3 * self.local_refiner_stripes * self.feat_dim
            self.local_refiner = nn.Sequential(
                nn.Linear(local_dim, local_rank, bias=False),
                nn.GELU(),
                nn.Linear(local_rank, self.feature_dim, bias=False),
            )
            nn.init.kaiming_normal_(self.local_refiner[0].weight)
            nn.init.zeros_(self.local_refiner[2].weight)
            self.local_classifier = nn.Linear(
                local_rank, self.num_classes, bias=False
            )
            self.local_classifier.apply(weights_init_classifier)

    @staticmethod
    def _read_modal_inputs(image, text):
        """
        Read RGB/NIR/TIR images and their text descriptions.

        Supports both normal training input:

            model(image=image_dict, text=text_dict)

        and the FLOPs-style input where text is stored inside image:

            image["text"]
        """
        if not isinstance(image, dict):
            raise TypeError(
                "image must be a dictionary containing RGB, NI and TI."
            )

        for key in ("RGB", "NI", "TI"):
            if key not in image:
                raise KeyError(
                    f"Missing image modality: {key}"
                )

        rgb = image["RGB"]
        nir = image["NI"]
        tir = image["TI"]

        if text is None and "text" in image:
            text = image["text"]

        if text is None:
            rgb_text = None
            nir_text = None
            tir_text = None
        else:
            rgb_text = text.get("rgb_text")
            nir_text = text.get("ni_text")
            tir_text = text.get("ti_text")

        return (
            rgb,
            nir,
            tir,
            rgb_text,
            nir_text,
            tir_text,
        )

    def _apply_missing_modality(
        self,
        rgb,
        nir,
        tir,
    ):
        """
        Preserve IDEA's missing-modality evaluation behavior.
        """
        miss = str(self.miss_type).lower()

        if miss in {"none", "nothing", ""}:
            return rgb, nir, tir

        if miss == "r":
            rgb = torch.zeros_like(rgb)

        elif miss == "n":
            nir = torch.zeros_like(nir)

        elif miss == "t":
            tir = torch.zeros_like(tir)

        elif miss == "rn":
            rgb = torch.zeros_like(rgb)
            nir = torch.zeros_like(nir)

        elif miss == "rt":
            rgb = torch.zeros_like(rgb)
            tir = torch.zeros_like(tir)

        elif miss == "nt":
            nir = torch.zeros_like(nir)
            tir = torch.zeros_like(tir)

        else:
            raise ValueError(
                f"Unsupported TEST.MISS value: {self.miss_type}"
            )

        return rgb, nir, tir

    def _extract_backbone_features(
        self,
        image,
        text,
        label,
        cam_label,
        view_label,
    ):
        """
        Extract tri-modal visual patch and global features.

        Text is still passed into IDEA's inverse-text backbone when
        MODEL.INVERSE=True, so CODA can retain the text-conditioned
        visual representation.
        """
        (
            rgb,
            nir,
            tir,
            rgb_text,
            nir_text,
            tir_text,
        ) = self._read_modal_inputs(
            image=image,
            text=text,
        )

        if not self.training:
            rgb, nir, tir = self._apply_missing_modality(
                rgb=rgb,
                nir=nir,
                tir=tir,
            )

        (
            rgb_v_tokens,
            rgb_v_global,
            _rgb_t_tokens,
            _rgb_t_global,
            rgb_text_condition,
        ) = self.BACKBONE(
            image=rgb,
            text=rgb_text,
            cam_label=cam_label,
            label=label,
            view_label=view_label,
            return_text_condition=True,
        )

        (
            nir_v_tokens,
            nir_v_global,
            _nir_t_tokens,
            _nir_t_global,
            nir_text_condition,
        ) = self.BACKBONE(
            image=nir,
            text=nir_text,
            cam_label=cam_label,
            label=label,
            view_label=view_label,
            return_text_condition=True,
        )

        (
            tir_v_tokens,
            tir_v_global,
            _tir_t_tokens,
            _tir_t_global,
            tir_text_condition,
        ) = self.BACKBONE(
            image=tir,
            text=tir_text,
            cam_label=cam_label,
            label=label,
            view_label=view_label,
            return_text_condition=True,
        )

        return (
            rgb_v_tokens,
            nir_v_tokens,
            tir_v_tokens,
            rgb_v_global,
            nir_v_global,
            tir_v_global,
            rgb_text_condition,
            nir_text_condition,
            tir_text_condition,
        )

    def forward(
        self,
        image,
        text=None,
        label=None,
        cam_label=None,
        view_label=None,
        return_pattern=1,
        writer=None,
        epoch=None,
        img_path=None,
        **kwargs,
    ):
        # Support the FLOPs input convention.
        if "cam_label" in image:
            cam_label = image["cam_label"]

        (
            rgb_tokens,
            nir_tokens,
            tir_tokens,
            rgb_global,
            nir_global,
            tir_global,
            rgb_text_global,
            nir_text_global,
            tir_text_global,
        ) = self._extract_backbone_features(
            image=image,
            text=text,
            label=label,
            cam_label=cam_label,
            view_label=view_label,
        )

        coda_output = self.coda_head(
            rgb_tokens=rgb_tokens,
            nir_tokens=nir_tokens,
            tir_tokens=tir_tokens,
            rgb_global=rgb_global,
            nir_global=nir_global,
            tir_global=tir_global,
            rgb_text_global=rgb_text_global,
            nir_text_global=nir_text_global,
            tir_text_global=tir_text_global,
            epoch=epoch,
        )

        raw_feature = coda_output.feature
        common_bn_feature = None
        if self.common_id_enabled:
            if coda_output.common_descriptor is None:
                raise RuntimeError(
                    "COMMON_ID_ENABLED requires COMMON_FUNNEL_ENABLED."
                )
            common_bn_feature = self.common_bottleneck(
                coda_output.common_descriptor
            )
            common_retrieval_delta = self.common_retrieval_projection(
                common_bn_feature
            )
            if (
                not self.training
                and self.common_retrieval_test_gate >= 0.0
            ):
                common_retrieval_gate = raw_feature.new_tensor(
                    self.common_retrieval_test_gate
                )
            else:
                common_retrieval_gate = torch.sigmoid(
                    self.common_retrieval_gate
                )
            raw_feature = (
                raw_feature
                + common_retrieval_gate * common_retrieval_delta
            )
            coda_output.statistics["common_id/retrieval_gate"] = (
                common_retrieval_gate.detach()
            )
        if self.global_residual_enabled:
            global_residual = torch.cat(
                (rgb_global, nir_global, tir_global), dim=-1
            )
            if not self.training and self.global_residual_test_gate >= 0.0:
                global_residual_gate = raw_feature.new_tensor(
                    self.global_residual_test_gate
                )
            else:
                global_residual_gate = torch.sigmoid(
                    self.global_residual_gate
                )
            raw_feature = (
                raw_feature
                + global_residual_gate * global_residual
            )
            coda_output.statistics["global_residual/gate"] = (
                global_residual_gate.detach()
            )
        if self.descriptor_adapter_enabled:
            raw_feature = raw_feature + self.descriptor_adapter(raw_feature)
        if self.local_refiner_enabled:
            local_parts = []
            for modal_tokens in (rgb_tokens, nir_tokens, tir_tokens):
                batch, count, dim = modal_tokens.shape
                if count % 8:
                    raise RuntimeError(
                        f"Expected an 8-row token grid, got {count} tokens"
                    )
                token_grid = modal_tokens.reshape(batch, 8, count // 8, dim)
                for stripe in torch.tensor_split(
                    token_grid, self.local_refiner_stripes, dim=1
                ):
                    local_parts.append(
                        F.normalize(stripe.mean(dim=(1, 2)), dim=1)
                    )
            local_feature = torch.cat(local_parts, dim=1)
            local_embedding = self.local_refiner[1](
                self.local_refiner[0](local_feature)
            )
            raw_feature = raw_feature + self.local_refiner[2](local_embedding)
        bn_feature = self.bottleneck_coda(
            raw_feature
        )

        if self.training:
            if label is None:
                raise ValueError(
                    "label must be provided during CODA training."
                )

            score = self.classifier_coda(
                bn_feature
            )
            # Deeply supervise the compact visual-token branch in the existing
            # identity space.  With frozen BN statistics and classifier weights,
            # gradients update only the requested visual fusion parameters.
            visual_aux_bn_feature = F.batch_norm(
                coda_output.visual_feature, self.bottleneck_coda.running_mean,
                self.bottleneck_coda.running_var, self.bottleneck_coda.weight,
                self.bottleneck_coda.bias, training=False, momentum=0.0,
                eps=self.bottleneck_coda.eps,
            )
            visual_aux_score = self.classifier_coda(
                visual_aux_bn_feature
            )
            if self.local_refiner_enabled:
                coda_output.losses["local_id"] = (
                    F.cross_entropy(
                        self.local_classifier(local_embedding),
                        label,
                        label_smoothing=0.1,
                    )
                    * self.local_id_weight
                )
            if self.common_id_enabled:
                common_score = self.common_classifier(
                    common_bn_feature
                )
                coda_output.losses["common_id"] = (
                    F.cross_entropy(
                        common_score,
                        label,
                        label_smoothing=0.1,
                    )
                    * self.common_id_weight
                )

            return {
                "score": score,
                "feature": raw_feature,
                "bn_feature": bn_feature,
                "visual_aux_feature": coda_output.visual_feature,
                "visual_aux_score": visual_aux_score,
                "aux_losses": coda_output.losses,
                "statistics": coda_output.statistics,
            }

        retrieval_feature = (
            bn_feature
            if self.neck_feat == "after"
            else raw_feature
        )
        if self.local_refiner_enabled:
            retrieval_feature = torch.cat(
                (
                    F.normalize(retrieval_feature, dim=1),
                    self.local_retrieval_scale
                    * F.normalize(local_embedding, dim=1),
                ),
                dim=1,
            )

        return {
            "CODA": retrieval_feature,
        }

    def load_param(self, trained_path):
        checkpoint=torch.load(trained_path,map_location="cpu",weights_only=True)
        checkpoint=checkpoint.get("state_dict",checkpoint)
        self.load_state_dict(checkpoint,strict=True)
        from utils.retraining_health import assert_decoder_health
        assert_decoder_health(self)
        print(f"Strictly loaded {len(checkpoint)} tensors and verified decoder health")

    def load_param_finetune(self, model_path):
        self.load_param(model_path)
        override = os.environ.get(
            "RGBNT_FINETUNE_COMMON_RETRIEVAL_GATE"
        )
        if override is not None:
            gate = float(override)
            if not 0.0 < gate < 1.0:
                raise ValueError(
                    "RGBNT_FINETUNE_COMMON_RETRIEVAL_GATE must be in (0, 1)"
                )
            with torch.no_grad():
                value = torch.tensor(
                    gate,
                    device=self.common_retrieval_gate.device,
                    dtype=self.common_retrieval_gate.dtype,
                )
                self.common_retrieval_gate.copy_(torch.logit(value))
            print(
                "Overrode finetune common retrieval gate to "
                f"{gate:.6f}"
            )

    def flops(self, shape=(3, 256, 128)):
        """
        Compute model FLOPs using the same convention as IDEA.
        """
        if (
            self.image_size[0] != shape[1]
            or self.image_size[1] != shape[2]
        ):
            shape = (
                3,
                self.image_size[0],
                self.image_size[1],
            )

        supported_ops = give_supported_ops()

        model = copy.deepcopy(self)
        model.cuda().eval()

        device = next(model.parameters()).device

        input_r = torch.ones(
            (1, *shape),
            device=device,
            dtype=torch.float32,
        )
        input_n = torch.ones(
            (1, *shape),
            device=device,
            dtype=torch.float32,
        )
        input_t = torch.ones(
            (1, *shape),
            device=device,
            dtype=torch.float32,
        )

        cam_label = torch.tensor(
            0,
            device=device,
            dtype=torch.int64,
        )

        model_input = {
            "RGB": input_r,
            "NI": input_n,
            "TI": input_t,
            "cam_label": cam_label,
            "text": {
                "rgb_text": clip.tokenize(
                    "just a test"
                ).cuda(),
                "ni_text": clip.tokenize(
                    "just a test"
                ).cuda(),
                "ti_text": clip.tokenize(
                    "just a test"
                ).cuda(),
            },
        }

        gflops, unsupported = flop_count(
            model=model,
            inputs=(model_input,),
            supported_ops=supported_ops,
        )

        del model, model_input

        return sum(gflops.values()) * 1e9


__factory_T_type = {
    "vit_base_patch16_224": vit_base_patch16_224,
    "deit_base_patch16_224": vit_base_patch16_224,
    "vit_small_patch16_224": vit_small_patch16_224,
    "deit_small_patch16_224": deit_small_patch16_224,
    "t2t_vit_t_24": t2t_vit_t_24,
}


def make_model(
    cfg,
    num_class,
    camera_num,
    view_num=0,
):
    if bool(cfg.CODA.ENABLED):
        model = CODA(
            num_classes=num_class,
            cfg=cfg,
            camera_num=camera_num,
            view_num=view_num,
            factory=__factory_T_type,
        )

        print(
            "===========Building CODA==========="
        )

    else:
        model = IDEA(
            num_classes=num_class,
            cfg=cfg,
            camera_num=camera_num,
            view_num=view_num,
            factory=__factory_T_type,
        )

        print(
            "===========Building IDEA==========="
        )

    return model
