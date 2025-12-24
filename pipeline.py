import yaml
import torch
import numpy as np
import librosa
from scipy.io.wavfile import write

from utils import ignore_warnings, parse_yaml, load_ss_model
from models.clap_encoder import CLAP_Encoder


def build_audiosep(
    config_yaml: str,
    checkpoint_path: str,
    device: torch.device,
    clap_ckpt_path: str = "checkpoint/music_speech_audioset_epoch_15_esc_89.98.pt",
):
    """
    สร้าง AudioSep model สำหรับทำ text-conditioned source separation

    - โหลด config จาก YAML
    - สร้าง CLAP encoder (ไม่โหลด pretrained ทันที)
    - โหลด pretrained CLAP อย่างปลอดภัยผ่าน load_audio_pretrained()
    - โหลด AudioSep separation model จาก Lightning checkpoint
    """

    ignore_warnings()
    configs = parse_yaml(config_yaml)

    # ---------------------------------------------------------
    # 1) สร้าง CLAP encoder (ตอนนี้ยังไม่โหลด .pt)
    # ---------------------------------------------------------
    query_encoder = CLAP_Encoder(
        pretrained_path=clap_ckpt_path,
        sampling_rate=32000,
        amodel="HTSAT-base",
    )

    # ---------------------------------------------------------
    # 2) โหลด pretrained weights ของ CLAP อย่างปลอดภัย
    #    (หลังจากที่ safe_globals ใน utils.py ทำงานแล้ว)
    # ---------------------------------------------------------
    try:
        query_encoder.load_audio_pretrained(clap_ckpt_path)
    except Exception as e:
        print(f"⚠️ Warning: failed to load CLAP pretrained weights from {clap_ckpt_path}")
        print("   จะใช้ random-initialized CLAP แทน (คุณภาพ separation จะด้อยลง)")
        print("   Error details:", repr(e))

    query_encoder = query_encoder.eval()

    # ---------------------------------------------------------
    # 3) โหลด AudioSep separation model จาก Lightning checkpoint
    #    (ภายใน utils.load_ss_model เราตั้ง weights_only=False แล้ว)
    # ---------------------------------------------------------
    model = load_ss_model(
        configs=configs,
        checkpoint_path=checkpoint_path,
        query_encoder=query_encoder,
    ).eval().to(device)

    print(f"✅ Loaded AudioSep model from [{checkpoint_path}]")
    return model


def separate_audio(
    model,
    audio_file: str,
    text: str,
    output_file: str,
    device: str = "cuda",
    use_chunk: bool = False,
):
    """
    รัน AudioSep แยกเสียงจากไฟล์ audio ตามคำอธิบายข้อความ

    Args:
        model: AudioSep model ที่ build จาก build_audiosep()
        audio_file: path ของไฟล์ input (.wav ฯลฯ)
        text: ข้อความอธิบายเสียงที่ต้องการแยก เช่น "water drops"
        output_file: path ของไฟล์ output .wav ที่จะบันทึก
        device: "cuda" หรือ "cpu"
        use_chunk: ถ้า True จะใช้ chunk_inference สำหรับไฟล์ยาวมาก
    """

    print(f"🎧 Separating audio from: {audio_file}")
    print(f"🔍 Query: {text}")

    # โหลดเสียงเป็น mono, sr=32000
    mixture, fs = librosa.load(audio_file, sr=32000, mono=True)

    with torch.no_grad():
        text_list = [text]

        # ---------------------------------------------------------
        # 1) เอา text embedding จาก CLAP
        # ---------------------------------------------------------
        conditions = model.query_encoder.get_query_embed(
            modality="text",
            text=text_list,
            device=device,
        )

        # ---------------------------------------------------------
        # 2) เตรียม input ให้ AudioSep
        #    mixture shape: [1, 1, T]
        # ---------------------------------------------------------
        input_dict = {
            "mixture": torch.tensor(mixture)[None, None, :].to(device),
            "condition": conditions,
        }

        # ---------------------------------------------------------
        # 3) รันโมเดล
        # ---------------------------------------------------------
        if use_chunk:
            sep_segment = model.ss_model.chunk_inference(input_dict)
            sep_segment = np.squeeze(sep_segment)
        else:
            out = model.ss_model(input_dict)
            # out["waveform"] shape: [1, 1, T] -> flatten เป็น [T]
            sep_segment = out["waveform"].squeeze().cpu().numpy()

        # ---------------------------------------------------------
        # 4) เซฟไฟล์เป็น 16-bit PCM WAV, sr=32000
        # ---------------------------------------------------------
        write(
            output_file,
            32000,
            np.round(sep_segment * 32767).astype(np.int16),
        )
        print(f"💾 Saved separated audio to [{output_file}]")
        
def remove_audio(
    model,
    audio_file: str,
    text: str,
    output_file: str,
    device: str = "cuda",
    use_chunk: bool = False,
):
    """
    Remove Mode: ลบเสียงตาม prompt ออกจาก mixture โดยตรง
    เช่น text="water drops" -> ลบน้ำหยดออก (แทนการแยกออก)
    """

    print(f"🧹 Removing target sound: {text}")
    print(f"🎧 From file: {audio_file}")

    # โหลด mixture
    mixture, fs = librosa.load(audio_file, sr=32000, mono=True)
    mixture_t = torch.tensor(mixture)[None, None, :].to(device)

    # 🔹 1) หา target sound (AudioSep ปกติ)
    with torch.no_grad():
        text_list = [text]
        conditions = model.query_encoder.get_query_embed(
            modality="text",
            text=text_list,
            device=device,
        )

        input_dict = {
            "mixture": mixture_t,
            "condition": conditions,
        }

        if use_chunk:
            target = model.ss_model.chunk_inference(input_dict)
            target = np.squeeze(target)
        else:
            out = model.ss_model(input_dict)
            target = out["waveform"].squeeze().cpu().numpy()

    # 🔹 2) Remove mode = mixture - target
    clean = mixture - target
    clean = np.clip(clean, -1.0, 1.0)

    # 🔹 3) Save
    write(
        output_file,
        32000,
        np.round(clean * 32767).astype(np.int16),
    )

    print(f"✅ Saved remove-mode audio to [{output_file}]")
    return clean



# ---------------------------------------------------------
# ใช้รันตรง ๆ จาก command line (ถ้าต้องการ)
# ---------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_audiosep(
        config_yaml="config/audiosep_base.yaml",
        checkpoint_path="checkpoint/step=3920000.ckpt",
        device=device,
        clap_ckpt_path="checkpoint/music_speech_audioset_epoch_15_esc_89.98.pt",
    )

    audio_file = "input.wav"
    text = "water drops"
    output_file = "separated_audio.wav"

    separate_audio(
        model,
        audio_file=audio_file,
        text=text,
        output_file=output_file,
        device=device,
    )
