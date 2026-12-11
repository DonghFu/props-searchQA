"""ES-OPD entrypoint; reuse SDAR resource pools, environments and skill loader."""

import hydra

from verl.trainer.main_sdar import run_sdar


@hydra.main(config_path="config", config_name="es_opd", version_base=None)
def main(config):
    run_sdar(config)


if __name__ == "__main__":
    main()
