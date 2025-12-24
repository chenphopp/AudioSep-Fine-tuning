from typing import Any, List
import random
import os

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR

import soundfile as sf
import numpy as np

from models.clap_encoder import CLAP_Encoder
from huggingface_hub import PyTorchModelHubMixin


class AudioSep(pl.LightningModule, PyTorchModelHubMixin):
    def __init__(
        self,
        ss_model: nn.Module = None,
        waveform_mixer=None,
        query_encoder: nn.Module = CLAP_Encoder().eval(),
        loss_function=None,
        optimizer_type: str = None,
        learning_rate: float = None,
        lr_lambda_func=None,
        use_text_ratio: float = 1.0,
        finetune_decoder_only: bool = False,
        train_film_too: bool = False,
        frozen_modules_eval: bool = True,
        sample_rate: int = 32000,
        debug_save_dir: str = "debug_audio",
    ):
        super().__init__()

        self.ss_model = ss_model
        self.waveform_mixer = waveform_mixer
        self.query_encoder = query_encoder
        self.query_encoder_type = self.query_encoder.encoder_type

        self.use_text_ratio = use_text_ratio
        self.loss_function = loss_function
        self.optimizer_type = optimizer_type
        self.learning_rate = learning_rate
        self.lr_lambda_func = lr_lambda_func

        self.finetune_decoder_only = finetune_decoder_only
        self.train_film_too = train_film_too
        self.frozen_modules_eval = frozen_modules_eval

        self.sample_rate = sample_rate
        self.debug_save_dir = debug_save_dir
        os.makedirs(self.debug_save_dir, exist_ok=True)

        if self.finetune_decoder_only:
            self._setup_decoder_only_finetune()

    # --------------------------------------------------
    # Freeze helpers
    # --------------------------------------------------
    @staticmethod
    def _set_requires_grad(module: nn.Module, requires_grad: bool):
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = requires_grad

    def _setup_decoder_only_finetune(self):
        # Freeze CLAP
        self._set_requires_grad(self.query_encoder, False)
        self.query_encoder.eval()

        # Freeze all ss_model
        self._set_requires_grad(self.ss_model, False)

        decoder_names = [
            "decoder_block1",
            "decoder_block2",
            "decoder_block3",
            "decoder_block4",
            "decoder_block5",
            "decoder_block6",
            "after_conv",
        ]

        roots: List[nn.Module] = []
        if hasattr(self.ss_model, "base"):
            roots.append(self.ss_model.base)
        roots.append(self.ss_model)

        for r in roots:
            for n in decoder_names:
                if hasattr(r, n):
                    self._set_requires_grad(getattr(r, n), True)

        if self.train_film_too and hasattr(self.ss_model, "film"):
            self._set_requires_grad(self.ss_model.film, True)

    def _set_frozen_modules_to_eval(self):
        if not self.frozen_modules_eval:
            return
        for m in self.ss_model.modules():
            trainable = any(
                p.requires_grad for p in m.parameters(recurse=False)
            )
            if not trainable:
                m.eval()

    def on_train_start(self):
        if self.finetune_decoder_only:
            self._set_frozen_modules_to_eval()

    def on_train_epoch_start(self):
        if self.finetune_decoder_only:
            self._set_frozen_modules_to_eval()

    # --------------------------------------------------
    # Training
    # --------------------------------------------------
    def training_step(self, batch_data_dict, batch_idx):
        random.seed(batch_idx)

        batch_audio_text = batch_data_dict["audio_text"]
        batch_text = batch_audio_text["text"]
        batch_audio = batch_audio_text["waveform"]

        # ---------------- SegmentMixer ----------------
        mixtures, segments = self.waveform_mixer(waveforms=batch_audio)

        # CC
        # --- NEW: compute background (what remains after removing the segment) ---
        background = mixtures - segments

        # --- NEW: detect "remove " in caption per sample ---
        is_remove = [t.strip().lower().startswith("remove ") for t in batch_text]

        # --- NEW: pick target per sample ---
        target_waveform = segments.clone()
        for i, flag in enumerate(is_remove):
            if flag:
                target_waveform[i] = background[i]


        if batch_idx == 0:
            print(
                "[DEBUG] mixtures:",
                mixtures.shape,
                mixtures.min().item(),
                mixtures.max().item(),
            )
            print(
                "[DEBUG] segments:",
                segments.shape,
                segments.min().item(),
                segments.max().item(),
            )

            # CC
            print("[DEBUG] batch_text[:5] =", batch_text[:5])
            print("[DEBUG] is_remove[:5] =", is_remove[:5])

        # ---------------- CLAP ----------------
        if self.query_encoder_type == "CLAP":
            conditions = self.query_encoder.get_query_embed(
                modality="hybird",
                text=batch_text,
                audio=segments.squeeze(1),
                use_text_ratio=self.use_text_ratio,
            )
        else:
            raise NotImplementedError

        input_dict = {
            "mixture": mixtures[:, None, :].squeeze(1),
            "condition": conditions,
        }

        # target_dict = {
        #     "segment": segments.squeeze(1),
        # }

        # CC
        target_dict = {
            "segment": target_waveform.squeeze(1),
        }


        # ---------------- Separation ----------------
        self.ss_model.train()
        sep_segment = self.ss_model(input_dict)["waveform"].squeeze()

        # ---------------- SAVE DEBUG WAV ----------------
        if batch_idx == 0:
            mix_np = mixtures[0].detach().cpu().float().numpy().squeeze()
            tgt_np = target_dict["segment"][0].detach().cpu().float().numpy().squeeze()
            pred_np = sep_segment[0].detach().cpu().float().numpy().squeeze()

            assert mix_np.ndim == 1
            assert tgt_np.ndim == 1
            assert pred_np.ndim == 1

            sf.write(
                os.path.join(self.debug_save_dir, "mixture.wav"),
                mix_np,
                self.sample_rate,
            )
            sf.write(
                os.path.join(self.debug_save_dir, "target_segment.wav"),
                tgt_np,
                self.sample_rate,
            )
            sf.write(
                os.path.join(self.debug_save_dir, "predicted_segment.wav"),
                pred_np,
                self.sample_rate,
            )

            print(f"✅ Saved debug wavs to: {self.debug_save_dir}")

        # ---------------- Loss ----------------
        output_dict = {"segment": sep_segment}
        loss = self.loss_function(output_dict, target_dict)
        self.log_dict({"train_loss": loss},
          prog_bar=True,
          on_step=True,
        )

        return loss

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------
    def configure_optimizers(self):
        params = [p for p in self.ss_model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise RuntimeError("No trainable parameters")

        optimizer = optim.AdamW(
            params=params,
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            amsgrad=True,
        )

        scheduler = LambdaLR(optimizer, self.lr_lambda_func)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


def get_model_class(model_type):
    if model_type == "ResUNet30":
        from models.resunet import ResUNet30
        return ResUNet30
    else:
        raise NotImplementedError
