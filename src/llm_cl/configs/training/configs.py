import os
import argparse
from omegaconf import OmegaConf

from datetime import datetime
def register_custom_resolvers():
    OmegaConf.register_resolver(
        "time_stamp",
        lambda : datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
        replace=True,
        use_cache=True,
    )
    OmegaConf.register_resolver(
        "idiv",
        lambda x, y, threshold=None: int(x // y) if threshold is None else max(int(x // y), int(threshold)),
        replace=True,
    )

def load_config():
    parser = argparse.ArgumentParser(description="config-name")
    parser.add_argument(
        "--config-path",
        type=str,
        default=os.path.dirname(os.path.abspath(__file__)),
        help="",
    )
    parser.add_argument(
        "--config-name", 
        type=str, 
        required=True,
        help="",
    )
    args, extras = parser.parse_known_args()
    register_custom_resolvers()

    # Load YAML config and merge with CLI overrides
    yaml_path = os.path.join(args.config_path, f"{args.config_name}.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Can not find yaml file: {yaml_path}")
    yaml_conf = OmegaConf.load(yaml_path)
    yaml_conf.merge_with_dotlist(extras)
    cfg = yaml_conf
    # cli_conf = OmegaConf.from_cli(extras)
    # cfg = OmegaConf.merge(yaml_conf, cli_conf)
    OmegaConf.resolve(cfg)

    cfg.config_path = args.config_path
    cfg.config_name = args.config_name
    return cfg