import argparse
import logging
import os
import pathlib
from typing import List, NoReturn

import torch
import lightning.pytorch as pl
from torch.utils.tensorboard import SummaryWriter
from lightning.pytorch.loggers import TensorBoardLogger

from data.datamodules import *
from utils import create_logging, parse_yaml
from models.resunet import *
from losses import get_loss_function
from models.audiosep import AudioSep, get_model_class
from data.waveform_mixers import SegmentMixer
from models.clap_encoder import CLAP_Encoder
from callbacks.base import CheckpointEveryNSteps
from optimizers.lr_schedulers import get_lr_lambda


# --------------------------------------------------
# Directory helpers
# --------------------------------------------------
def get_dirs(
    workspace: str,
    filename: str,
    config_yaml: str,
    devices_num: int
) -> List[str]:

    os.makedirs(workspace, exist_ok=True)
    yaml_name = pathlib.Path(config_yaml).stem

    checkpoints_dir = os.path.join(
        workspace, "checkpoints", filename, f"{yaml_name},devices={devices_num}"
    )
    os.makedirs(checkpoints_dir, exist_ok=True)

    logs_dir = os.path.join(
        workspace, "logs", filename, f"{yaml_name},devices={devices_num}"
    )
    os.makedirs(logs_dir, exist_ok=True)

    create_logging(logs_dir, filemode="w")

    tf_logs_dir = os.path.join(
        workspace, "tf_logs", filename, f"{yaml_name},devices={devices_num}"
    )

    statistics_path = os.path.join(
        workspace,
        "statistics",
        filename,
        f"{yaml_name},devices={devices_num}",
        "statistics.pkl",
    )
    os.makedirs(os.path.dirname(statistics_path), exist_ok=True)

    return checkpoints_dir, logs_dir, tf_logs_dir, statistics_path


# --------------------------------------------------
# Data module
# --------------------------------------------------
def get_data_module(
    config_yaml: str,
    num_workers: int,
    batch_size: int,
) -> DataModule:

    configs = parse_yaml(config_yaml)
    sampling_rate = configs["data"]["sampling_rate"]
    segment_seconds = configs["data"]["segment_seconds"]
    datafiles = configs["data"]["datafiles"]

    dataset = AudioTextDataset(
        datafiles=datafiles,
        sampling_rate=sampling_rate,
        max_clip_len=segment_seconds,
    )

    data_module = DataModule(
        train_dataset=dataset,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    return data_module


# --------------------------------------------------
# Train
# --------------------------------------------------
def train(args) -> NoReturn:

    workspace = args.workspace
    config_yaml = args.config_yaml
    filename = args.filename

    devices_num = torch.cuda.device_count()
    configs = parse_yaml(config_yaml)

    # -------------------------
    # Data config
    # -------------------------
    max_mix_num = configs["data"]["max_mix_num"]
    lower_db = configs["data"]["loudness_norm"]["lower_db"]
    higher_db = configs["data"]["loudness_norm"]["higher_db"]

    # -------------------------
    # Model config
    # -------------------------
    query_net = configs["model"]["query_net"]
    model_type = configs["model"]["model_type"]
    input_channels = configs["model"]["input_channels"]
    output_channels = configs["model"]["output_channels"]
    condition_size = configs["model"]["condition_size"]
    use_text_ratio = configs["model"]["use_text_ratio"]

    # -------------------------
    # Training config
    # -------------------------
    num_nodes = configs["train"]["num_nodes"]
    batch_size = configs["train"]["batch_size_per_device"]
    sync_batchnorm = configs["train"]["sync_batchnorm"]
    num_workers = configs["train"]["num_workers"]
    loss_type = configs["train"]["loss_type"]
    optimizer_type = configs["train"]["optimizer"]["optimizer_type"]
    learning_rate = float(configs["train"]["optimizer"]["learning_rate"])
    lr_lambda_type = configs["train"]["optimizer"]["lr_lambda_type"]
    warm_up_steps = configs["train"]["optimizer"]["warm_up_steps"]
    reduce_lr_steps = configs["train"]["optimizer"]["reduce_lr_steps"]
    save_step_frequency = configs["train"]["save_step_frequency"]

    # -------------------------
    # Directories
    # -------------------------
    checkpoints_dir, logs_dir, tf_logs_dir, statistics_path = get_dirs(
        workspace, filename, config_yaml, devices_num
    )

    logging.info(configs)

    # -------------------------
    # Data module
    # -------------------------
    data_module = get_data_module(
        config_yaml=config_yaml,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # -------------------------
    # Separation model
    # -------------------------
    Model = get_model_class(model_type=model_type)
    ss_model = Model(
        input_channels=input_channels,
        output_channels=output_channels,
        condition_size=condition_size,
    )

    # -------------------------
    # Loss
    # -------------------------
    loss_function = get_loss_function(loss_type)

    segment_mixer = SegmentMixer(
        max_mix_num=max_mix_num,
        lower_db=lower_db,
        higher_db=higher_db,
    )

    if query_net == "CLAP":
        query_encoder = CLAP_Encoder()
    else:
        raise NotImplementedError

    lr_lambda_func = get_lr_lambda(
        lr_lambda_type=lr_lambda_type,
        warm_up_steps=warm_up_steps,
        reduce_lr_steps=reduce_lr_steps,
    )

    # ==================================================
    # AudioSep model (decoder-only fine-tuning)
    # ==================================================
    pl_model = AudioSep(
        ss_model=ss_model,
        waveform_mixer=segment_mixer,
        query_encoder=query_encoder,
        loss_function=loss_function,
        optimizer_type=optimizer_type,
        learning_rate=learning_rate,
        lr_lambda_func=lr_lambda_func,
        use_text_ratio=use_text_ratio,
        finetune_decoder_only=True,
        train_film_too=False,
    )

    # -------------------------
    # Load pretrained AudioSep
    # -------------------------
    pretrained_ckpt = (
        "/content/drive/MyDrive/"
        "AudioSep/checkpoint/audiosep_base_4M_steps.ckpt"
    )

    print(f"[INFO] Loading AudioSep checkpoint: {pretrained_ckpt}")
    state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)
    pl_model.load_state_dict(state["state_dict"], strict=False)
    print("✅ AudioSep checkpoint loaded")

    # -------------------------
    # Callbacks
    # -------------------------
    checkpoint_every_n_steps = CheckpointEveryNSteps(
        checkpoints_dir=checkpoints_dir,
        save_step_frequency=save_step_frequency,
    )

    callbacks = [checkpoint_every_n_steps]

    # -------------------------
    # TensorBoard Logger
    # -------------------------
    tb_logger = TensorBoardLogger(
        save_dir=tf_logs_dir,
        name="audiosep_train"
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = pl.Trainer(
        accelerator="auto",
        devices="auto",
        num_nodes=num_nodes,
        precision="16-mixed",      # ลด VRAM
        logger=tb_logger,          # ⭐ สำหรับกราฟ
        callbacks=callbacks,
        max_epochs=-1,
        log_every_n_steps=50,
        sync_batchnorm=sync_batchnorm,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # -------------------------
    # Clear CUDA cache
    # -------------------------
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("✅ CUDA cache cleared")

    # -------------------------
    # Train
    # -------------------------
    trainer.fit(
        model=pl_model,
        datamodule=data_module,
        ckpt_path=None,
    )


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace",
        type=str,
        required=True,
        help="Directory of workspace."
    )

    parser.add_argument(
        "--config_yaml",
        type=str,
        required=True,
        help="Path to config yaml."
    )

    args = parser.parse_args()
    args.filename = pathlib.Path(__file__).stem

    train(args)

