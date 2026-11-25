# from yacs.config import CfgNode as CN

# _C = CN()

# # ===================== MODEL CONFIGURATION =====================
# _C.MODEL = CN()
# _C.MODEL.DEVICE = "cuda"  # Device to use for training (options: 'cuda' or 'cpu')
# _C.MODEL.DEVICE_ID = '0'  # GPU ID to use
# _C.MODEL.NAME = 'IDEA'  # Name of the model
# _C.MODEL.PRETRAIN_PATH_T = './PTH/ViT-B-16.pt'  # Path to the pretrained CLIP backbone
# _C.MODEL.NECK = 'bnneck'  # Whether to use BNNeck (options: 'bnneck' or 'no')
# _C.MODEL.IF_WITH_CENTER = 'no'  # Whether to include center loss in training (options: 'yes' or 'no')
# _C.MODEL.ID_LOSS_TYPE = 'softmax'  # Type of ID loss
# _C.MODEL.METRIC_LOSS_TYPE = 'triplet'  # Type of metric loss (options: 'triplet', 'center', 'triplet_center')
# _C.MODEL.ID_LOSS_WEIGHT = 0.25  # Weight for ID loss，0.25 for CLIP, 1.0 for ViT
# _C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0  # Weight for triplet loss
# _C.MODEL.DIST_TRAIN = False  # Whether to train with multi-GPU DDP mode (options: True or False)
# _C.MODEL.IF_LABELSMOOTH = 'on'  # Whether to use label smoothing (options: 'on' or 'off')

# # Borrowed from MambaPro
# _C.MODEL.PROMPT = False  # Whether to enable prompt tuning
# _C.MODEL.ADAPTER = False  # Whether to enable adapter tuning
# _C.MODEL.FROZEN = False  # Whether to freeze the backbone

# # Transformer settings
# _C.MODEL.DROP_PATH = 0.1  # DropPath rate
# _C.MODEL.DROP_OUT = 0.0  # Dropout rate
# _C.MODEL.ATT_DROP_RATE = 0.0  # Attention dropout rate
# _C.MODEL.TRANSFORMER_TYPE = 'vit_base_patch16_224'  # Type of transformer
# _C.MODEL.STRIDE_SIZE = [16, 16]  # Stride size for feature extraction
# _C.MODEL.FORWARD = 'old'  # Forward function type in the backbone (options: 'cls return' or 'patch return')
# _C.MODEL.DIRECT = 1  # Whether to use contact features

# # SIE parameters
# _C.MODEL.SIE_COE = 1.0  # Coefficient for SIE
# _C.MODEL.SIE_CAMERA = True  # Whether to use camera information
# _C.MODEL.SIE_VIEW = False  # Whether to use view information (not used)

# # IDEA-specific configurations
# _C.MODEL.PREFIX = True  # Whether to use modal prefixes in dataloader processing
# _C.MODEL.TEXT_PROMPT = 2  # Number of learnable text prompts in InverseNet
# _C.MODEL.INVERSE = True  # Whether to use the inverse network in IMFE
# _C.MODEL.DA = True  # Whether to use deformable aggregation
# _C.MODEL.DA_SHARE = False  # Whether to share offsets across modalities
# _C.MODEL.OFF_FAC = 5.0  # Offset factor to control offset magnitude

# # ===================== INPUT CONFIGURATION =====================
# _C.INPUT = CN()
# _C.INPUT.SIZE_TRAIN = [256, 128]  # Image size during training
# _C.INPUT.SIZE_TEST = [256, 128]  # Image size during testing
# _C.INPUT.PROB = 0.5  # Probability for random horizontal flip
# _C.INPUT.RE_PROB = 0.5  # Probability for random erasing
# _C.INPUT.PIXEL_MEAN = [0.5, 0.5, 0.5]  # Mean values for image normalization
# _C.INPUT.PIXEL_STD = [0.5, 0.5, 0.5]  # Standard deviation values for image normalization
# _C.INPUT.PADDING = 10  # Padding size for images

# # ===================== DATASET CONFIGURATION =====================
# _C.DATASETS = CN()
# _C.DATASETS.NAMES = ('RGBNT201')  # Names of datasets for training
# _C.DATASETS.ROOT_DIR = './data'  # Root directory for datasets

# # ===================== DATALOADER CONFIGURATION =====================
# _C.DATALOADER = CN()
# _C.DATALOADER.NUM_WORKERS = 14  # Number of data loading threads
# _C.DATALOADER.SAMPLER = 'softmax_triplet'  # Sampler for data loading
# _C.DATALOADER.NUM_INSTANCE = 8  # Number of instances per batch

# # ===================== SOLVER CONFIGURATION =====================
# _C.SOLVER = CN()
# _C.SOLVER.OPTIMIZER_NAME = "Adam"  # Name of optimizer
# _C.SOLVER.MAX_EPOCHS = 50  # Maximum number of training epochs
# _C.SOLVER.BASE_LR = 0.00035  # Base learning rate
# _C.SOLVER.LARGE_FC_LR = False  # Whether to use a larger learning rate for fully connected layers
# _C.SOLVER.BIAS_LR_FACTOR = 2  # Learning rate factor for bias terms
# _C.SOLVER.MOMENTUM = 0.9  # Momentum for optimizer
# _C.SOLVER.MARGIN = 0.3  # Margin for triplet loss
# _C.SOLVER.CLUSTER_MARGIN = 0.3  # Margin for cluster loss
# _C.SOLVER.CENTER_LR = 0.5  # Learning rate for center loss
# _C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005  # Weight for center loss
# _C.SOLVER.RANGE_K = 2  # K value for range loss
# _C.SOLVER.RANGE_MARGIN = 0.3  # Margin for range loss
# _C.SOLVER.RANGE_ALPHA = 0  # Alpha value for range loss
# _C.SOLVER.RANGE_BETA = 1  # Beta value for range loss
# _C.SOLVER.RANGE_LOSS_WEIGHT = 1  # Weight for range loss
# _C.SOLVER.WEIGHT_DECAY = 0.0001  # Weight decay for optimizer
# _C.SOLVER.WEIGHT_DECAY_BIAS = 0.0001  # Weight decay for bias terms
# _C.SOLVER.GAMMA = 0.1  # Decay rate for learning rate
# _C.SOLVER.STEPS = (40, 70)  # Steps for learning rate decay
# _C.SOLVER.WARMUP_FACTOR = 0.01  # Warmup factor for learning rate
# _C.SOLVER.WARMUP_ITERS = 10  # Number of warmup iterations
# _C.SOLVER.WARMUP_METHOD = "linear"  # Warmup method (options: 'constant', 'linear')
# _C.SOLVER.COSINE_MARGIN = 0.5  # Margin for cosine loss
# _C.SOLVER.COSINE_SCALE = 30  # Scale for cosine loss
# _C.SOLVER.SEED = 1111  # Random seed for reproducibility
# _C.MODEL.NO_MARGIN = True  # Whether to disable margin
# _C.SOLVER.CHECKPOINT_PERIOD = 50  # Period for saving checkpoints
# _C.SOLVER.LOG_PERIOD = 10  # Period for logging training progress
# _C.SOLVER.EVAL_PERIOD = 1  # Period for evaluation
# _C.SOLVER.IMS_PER_BATCH = 64  # Number of images per batch

# Deformable fusion module LR (constant, not affected by cosine decay)

# # ===================== TEST CONFIGURATION =====================
# _C.TEST = CN()
# _C.TEST.IMS_PER_BATCH = 128  # Number of images per batch during testing
# _C.TEST.RE_RANKING = 'no'  # Whether to use re-ranking (options: 'yes', 'no')
# _C.TEST.WEIGHT = ""  # Path to the trained model weights
# _C.TEST.NECK_FEAT = 'before'  # Which BNNeck feature to use for testing (options: 'before' or 'after')
# _C.TEST.FEAT_NORM = 'yes'  # Whether to normalize features before testing
# _C.TEST.MISS = 'None'  # Modality missing pattern (options: 'None', 'r', 'n', 't', 'rn', 'rt', 'nt')

# # ===================== MISC OPTIONS =====================
# _C.OUTPUT_DIR = "./IDEA"  # Output directory for checkpoints and logs


from yacs.config import CfgNode as CN


_C = CN()


# ===================== MODEL CONFIGURATION =====================
_C.MODEL = CN()

_C.MODEL.DEVICE = "cuda"
_C.MODEL.DEVICE_ID = "0"

# Model name
_C.MODEL.NAME = "IDEA"

# Backbone
_C.MODEL.PRETRAIN_PATH_T = "./PTH/ViT-B-16.pt"
_C.MODEL.FINETUNE_PATH = ""
_C.MODEL.TRANSFORMER_TYPE = "vit_base_patch16_224"
_C.MODEL.STRIDE_SIZE = [16, 16]
_C.MODEL.FORWARD = "old"

# ReID head
_C.MODEL.NECK = "bnneck"
_C.MODEL.IF_WITH_CENTER = "no"
_C.MODEL.ID_LOSS_TYPE = "softmax"
_C.MODEL.METRIC_LOSS_TYPE = "triplet"
_C.MODEL.ID_LOSS_WEIGHT = 0.25
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
_C.MODEL.IF_LABELSMOOTH = "on"
_C.MODEL.NO_MARGIN = True

# Distributed training
_C.MODEL.DIST_TRAIN = False

# Borrowed from MambaPro
_C.MODEL.PROMPT = False
_C.MODEL.ADAPTER = False
_C.MODEL.FROZEN = False

# Transformer regularization
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0

# Original IDEA feature supervision
_C.MODEL.DIRECT = 1

# SIE parameters
_C.MODEL.SIE_COE = 1.0
_C.MODEL.SIE_CAMERA = True
_C.MODEL.SIE_VIEW = False

# IDEA-specific configurations
_C.MODEL.PREFIX = True
_C.MODEL.TEXT_PROMPT = 2
_C.MODEL.INVERSE = True

# Original IDEA CDA switch.
# When CODA is enabled, CDA will not be used.
_C.MODEL.DA = True
_C.MODEL.DA_SHARE = False
_C.MODEL.OFF_FAC = 5.0


# ===================== CODA CONFIGURATION =====================
_C.CODA = CN()

# Master switch
_C.CODA.ENABLED = False


# --------------------- Token Selection ---------------------
_C.CODA.TOKEN_SELECTION = True
# When True, token selection runs in interactive fusion mode (Stage 1 fast path)
# See modeling.coda.token_selection.SelectInteractiveModule
_C.CODA.INTERACTIVE_MODE = False


# Stage 2: TokenSelection (Signal-paper) + DynamicDeformableMoE (no allocation/HSIC/vol/OT)
_C.CODA.STAGE2_ENABLED = False
_C.CODA.STAGE2_TOPK = 112
# Compact final interaction: keep all JESD common slots and the most
# CLS-related modality-specific residual tokens from each modality.  A value
# of 0 keeps the full refined token sequence.
_C.CODA.COMPACT_FUSION_SPECIFIC_TOPK = 0
# Initial contribution of the compact visual-token interaction to the global
# descriptor.  This is a probability and is converted to a trainable logit.
_C.CODA.VISUAL_INTERACTION_GATE_INIT = 0.05
# Stage 3: Allocation + Dual CDA + Dual ModalInteractive
_C.CODA.STAGE3_ENABLED = False

# When True, uses DeformableTokenExpert on selected tokens (Stage 2)
# Per-modality deformable aggregation bypasses allocation/HSIC/Volume/OT
_C.CODA.USE_TOKEN_MOE = False

# Number of tokens selected through intra-modal scoring
_C.CODA.INTRA_TOPK = 80

# Number of tokens selected through inter-modal scoring
_C.CODA.INTER_TOPK = 80

# Options:
#   "hard": unselected tokens are completely removed
#   "residual": unselected tokens retain a small response
_C.CODA.SELECTION_MODE = "residual"

# Residual weight assigned to unselected tokens
_C.CODA.RESIDUAL_RATIO = 0.1


# --------------------- Channel Allocation ---------------------
_C.CODA.ALLOCATION_REDUCTION = 16
_C.CODA.ALLOCATION_DROPOUT = 0.0

# Expected mean ratio assigned to the common branch
_C.CODA.COMMON_RATIO = 0.5

# Weak anti-collapse constraint for allocation gate
_C.CODA.BALANCE_WEIGHT = 0.01

# Entropy regularization to push allocation gates toward 0 or 1
_C.CODA.ALLOCATION_ENTROPY_WEIGHT = 0.0

# Temperature for gate sigmoid (lower = sharper gates)
_C.CODA.ALLOCATION_TEMPERATURE = 0.5


# --------------------- HSIC Independence ---------------------
_C.CODA.HSIC_WEIGHT = 0.1


# --------------------- Common Volume Alignment ---------------------
_C.CODA.VOLUME_WEIGHT = 0.1
_C.CODA.VOLUME_EPS = 1e-6

# False:
#   sqrt(det(G + eps * I))
#
# True:
#   0.5 * logdet(G + eps * I)
_C.CODA.USE_LOG_VOLUME = False


# --------------------- Specific Geometry OT ---------------------
_C.CODA.OT_WEIGHT = 0.05

# Entropic regularization coefficient
_C.CODA.OT_EPSILON = 0.05

# Number of Sinkhorn iterations
_C.CODA.OT_ITERATIONS = 20

# Number of nearest geometric distances used for each token
_C.CODA.OT_NEIGHBORS = 32

# Maximum number of tokens used in OT.
# Set <= 0 to use all tokens.
_C.CODA.OT_MAX_TOKENS = 80

# Whether to detach Sinkhorn transport plan
_C.CODA.OT_DETACH_PLAN = False


# --------------------- Dynamic Deformable MoE ---------------------
_C.CODA.NUM_EXPERTS = 3

# Output dimension generated by each modality branch.
# Final CODA feature dimension:
#   3 * EXPERT_DIM
_C.CODA.EXPERT_DIM = 512

_C.CODA.ROUTER_HIDDEN_DIM = 512
_C.CODA.ROUTER_TEMPERATURE = 1.0

# 0 means dense routing over all experts
_C.CODA.ROUTER_TOPK = 0

# Router entropy penalty to prevent uniform softmax
_C.CODA.ROUTER_ENTROPY_WEIGHT = 0.0

# Maximum deformable offset in patch-grid coordinates
_C.CODA.MAX_OFFSET = 2.0

# Prevent all samples from collapsing onto one expert
_C.CODA.MOE_BALANCE_WEIGHT = 0.01

# Text-conditioned common-subspace funnel
_C.CODA.COMMON_FUNNEL_ENABLED = False
_C.CODA.JESD_ENABLED = True
_C.CODA.JESD_SHARED_CODE = True
_C.CODA.JESD_MODALITY_ADAPTER = True
_C.CODA.JESD_LATENT_DIM = 64
_C.CODA.JESD_ADAPTER_RANK = 8
_C.CODA.JESD_RIDGE = 0.01
_C.CODA.COMMON_NUM_SLOTS = 4
_C.CODA.COMMON_NUM_HEADS = 8
_C.CODA.COMMON_RESIDUAL_INIT = -2.9444
_C.CODA.COMMON_COMPACT_WEIGHT = 0.0
_C.CODA.COMMON_CAPACITY_WEIGHT = 0.0
_C.CODA.COMMON_VARIANCE_TARGET = 1.0
_C.CODA.COMMON_GRAM_WEIGHT = 0.0
_C.CODA.COMMON_VOLUME_WEIGHT = 0.005
_C.CODA.COMMON_VOLUME_EPS = 0.0001
_C.CODA.SPECIFIC_OT_WEIGHT = 0.005
_C.CODA.COMMON_DME_ENABLED = False
_C.CODA.COMMON_DME_INIT = -4.5951
_C.CODA.COMMON_DME_TEST_GATE = -1.0
_C.CODA.DEFORMABLE_EXPERTS_ENABLED = True
_C.CODA.PROPERTY_EXPERTS_ENABLED = False
_C.CODA.PROPERTY_EXPERT_BOTTLENECK = 64
_C.CODA.PROPERTY_EXPERT_GATE_INIT = -2.1972
_C.CODA.PROPERTY_EXPERT_SCALE = 1.0
_C.CODA.GLOBAL_RESIDUAL_ENABLED = False
_C.CODA.GLOBAL_RESIDUAL_INIT = -4.5951
_C.CODA.GLOBAL_RESIDUAL_TEST_GATE = -1.0
_C.CODA.DESCRIPTOR_ADAPTER_ENABLED = False
_C.CODA.DESCRIPTOR_ADAPTER_RANK = 128
_C.CODA.LOCAL_REFINER_ENABLED = False
_C.CODA.LOCAL_REFINER_STRIPES = 4
_C.CODA.LOCAL_REFINER_RANK = 256
_C.CODA.LOCAL_ID_WEIGHT = 0.25
_C.CODA.LOCAL_RETRIEVAL_SCALE = 0.25
_C.CODA.AUX_WARMUP_EPOCHS = 5
_C.CODA.COMMON_ID_ENABLED = False
_C.CODA.COMMON_ID_WEIGHT = 0.25
_C.CODA.COMMON_RETRIEVAL_INIT = -4.5951
_C.CODA.COMMON_RETRIEVAL_TEST_GATE = -1.0
_C.CODA.SOFT_DENOISE_ENABLED = False
_C.CODA.SOFT_DENOISE_TEMPERATURE = 0.5
_C.CODA.SOFT_DENOISE_ENHANCE_INIT = 0.10
_C.CODA.SOFT_DENOISE_SUPPRESS_INIT = 0.10
_C.CODA.SOFT_DENOISE_MIN_WEIGHT = 0.20


# ===================== INPUT CONFIGURATION =====================
_C.INPUT = CN()

_C.INPUT.SIZE_TRAIN = [256, 128]
_C.INPUT.SIZE_TEST = [256, 128]

_C.INPUT.PROB = 0.5
_C.INPUT.RE_PROB = 0.5

_C.INPUT.PIXEL_MEAN = [0.5, 0.5, 0.5]
_C.INPUT.PIXEL_STD = [0.5, 0.5, 0.5]

_C.INPUT.PADDING = 10


# ===================== DATASET CONFIGURATION =====================
_C.DATASETS = CN()

_C.DATASETS.NAMES = "RGBNT201"
_C.DATASETS.ROOT_DIR = "./data"


# ===================== DATALOADER CONFIGURATION =====================
_C.DATALOADER = CN()

_C.DATALOADER.NUM_WORKERS = 14
_C.DATALOADER.SAMPLER = "softmax_triplet"
_C.DATALOADER.NUM_INSTANCE = 8


# ===================== SOLVER CONFIGURATION =====================
_C.SOLVER = CN()

_C.SOLVER.OPTIMIZER_NAME = "Adam"
_C.SOLVER.MAX_EPOCHS = 50

_C.SOLVER.BASE_LR = 0.00035
_C.SOLVER.LARGE_FC_LR = False
_C.SOLVER.BIAS_LR_FACTOR = 2
_C.SOLVER.MOMENTUM = 0.9

# Metric learning
_C.SOLVER.MARGIN = 0.3
_C.SOLVER.CLUSTER_MARGIN = 0.3

# Center loss
_C.SOLVER.CENTER_LR = 0.5
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005

# Range loss
_C.SOLVER.RANGE_K = 2
_C.SOLVER.RANGE_MARGIN = 0.3
_C.SOLVER.RANGE_ALPHA = 0
_C.SOLVER.RANGE_BETA = 1
_C.SOLVER.RANGE_LOSS_WEIGHT = 1

# Weight decay
_C.SOLVER.WEIGHT_DECAY = 0.0001
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.0001

# Step scheduler
_C.SOLVER.GAMMA = 0.1
_C.SOLVER.STEPS = (40, 70)

# Warmup
_C.SOLVER.WARMUP_FACTOR = 0.01
_C.SOLVER.WARMUP_ITERS = 10
_C.SOLVER.WARMUP_METHOD = "linear"

# Cosine-based losses
_C.SOLVER.COSINE_MARGIN = 0.5
_C.SOLVER.COSINE_SCALE = 30

# Reproducibility
_C.SOLVER.SEED = 1111

# Saving and logging
_C.SOLVER.CHECKPOINT_PERIOD = 50
_C.SOLVER.LOG_PERIOD = 10
_C.SOLVER.EVAL_PERIOD = 1

# Training batch size
_C.SOLVER.IMS_PER_BATCH = 64

# Deformable fusion module LR (constant, not affected by cosine decay)
_C.SOLVER.DEFORMABLE_LR = 0.00005
_C.SOLVER.COMMON_LR = 0.0001
_C.SOLVER.SOFT_DENOISE_LR = 0.0001
_C.SOLVER.FINETUNE_TRAINABLE = []
_C.SOLVER.FREEZE_BN_STATS = False
_C.SOLVER.MIN_BEST_MAP = 0.0


# ===================== TEST CONFIGURATION =====================
_C.TEST = CN()

_C.TEST.IMS_PER_BATCH = 128
_C.TEST.RE_RANKING = "no"
_C.TEST.WEIGHT = ""

_C.TEST.FEAT_NORM = "yes"

# Options:
#   "before": feature before BNNeck
#   "after": feature after BNNeck
_C.TEST.NECK_FEAT = "before"

_C.TEST.MISS = "None"
_C.TEST.RAW_BN_RATIO = 1.0

_C.OUTPUT_DIR = "./IDEA"
