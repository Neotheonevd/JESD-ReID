import os
import math
from config import cfg
import argparse
from data import make_dataloader
from modeling import make_model
from engine.processor import do_inference
from utils.logger import setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IDEA Testing")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("IDEA", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    model.eval()
    model.load_param(cfg.TEST.WEIGHT)
    test_gate = float(
        getattr(cfg.CODA, "COMMON_RETRIEVAL_TEST_GATE", -1.0)
    )
    if test_gate >= 0.0:
        if not 0.0 < test_gate < 1.0:
            if test_gate == 0.0:
                gate_logit = -20.0
            else:
                raise ValueError(
                    "COMMON_RETRIEVAL_TEST_GATE must be in [0, 1)."
                )
        else:
            gate_logit = math.log(test_gate / (1.0 - test_gate))
        model.common_retrieval_gate.data.fill_(gate_logit)
        logger.info(
            "Override Common retrieval gate for evaluation: %.4f",
            test_gate,
        )
    do_inference(cfg, model, val_loader, num_query, logger)
