import librosa
import numpy as np
import soundfile as sf
import os

# --- 1. กำหนดชื่อไฟล์ ---
# S1: Target Audio (เสียงที่โมเดลต้อง 'ดึง' ออกมา)
FILE_TARGET = '/content/segment-4818.wav'
# S2: Unwanted Audio (เสียงรบกวน)
FILE_UNWANTED = '/content/segment-4817.wav'

# กำหนดชื่อไฟล์เอาท์พุต
OUTPUT_MIXTURE = 'mixture_audio_2sources_32kHz.wav'
OUTPUT_TARGET_GT = 'target_audio_ground_truth_2sources_32kHz.wav'

# Sample Rate อ้างอิงตาม AudioSep
SAMPLE_RATE = 32000

# น้ำหนักในการผสม
WEIGHTS = {
    FILE_TARGET: 1.0,
    FILE_UNWANTED: 1.0,
}

def mix_audio_files_2_sources(target_file, unwanted_file, output_mixture_path, output_target_path, sr, weights):
    """
    โหลด, ปรับความยาว, ผสมไฟล์เสียง 2 ไฟล์เพื่อสร้าง Mixture และ Target Audio (Ground Truth)
    """

    file_paths = [target_file, unwanted_file]
    audio_data = {}
    max_len = 0

    print(f"Loading and resampling audio files to SR={sr}...")
    for file in file_paths:
        try:
            # โหลดไฟล์และแปลงเป็นโมโน พร้อม Resample ไปยัง SR ที่กำหนด
            data, _ = librosa.load(file, sr=sr, mono=True)
            audio_data[file] = data
            if len(data) > max_len:
                max_len = len(data)
        except Exception as e:
            print(f"ERROR loading {file}: {e}")
            return

    # 2. ปรับความยาวและสร้าง Mixture/Target

    # Target Audio (Ground Truth) คือ S1 (ไฟล์ที่เราต้องการดึงออกมา)
    target_sum = np.zeros(max_len, dtype=np.float32)

    # Mixture Audio คือผลรวมของไฟล์ทั้งหมด (S1 + S2)
    mixture_sum = np.zeros(max_len, dtype=np.float32)

    for file, data in audio_data.items():
        padded_data = np.pad(data, (0, max_len - len(data)), 'constant', constant_values=(0, 0))
        weighted_data = padded_data * weights.get(file, 1.0)

        # สร้าง Mixture
        mixture_sum += weighted_data

        # สร้าง Target Ground Truth
        if file == target_file:
            target_sum += weighted_data

    # 3. Normalize ข้อมูล
    max_abs = np.max(np.abs(mixture_sum))

    if max_abs > 0:
        mixture_normalized = mixture_sum / max_abs
        target_normalized = target_sum / max_abs
    else:
        mixture_normalized = mixture_sum
        target_normalized = target_sum

    # 4. บันทึกไฟล์
    sf.write(output_mixture_path, mixture_normalized, sr)
    sf.write(output_target_path, target_normalized, sr)

    print("--- Process Complete ---")
    print(f"Sample Rate: {sr} Hz")
    print(f"Mixture Audio (S1 + S2) saved to: {output_mixture_path}")
    print(f"Target Audio GT (S1) saved to: {output_target_path}")


if __name__ == '__main__':

    required_files = [FILE_TARGET, FILE_UNWANTED]
    missing_files = [f for f in required_files if not os.path.exists(f)]

    if missing_files:
        print("ERROR: พบไฟล์เสียงที่ไม่ครบถ้วน กรุณาวางไฟล์เหล่านี้ในโฟลเดอร์เดียวกัน:")
        for f in missing_files:
            # ใช้ชื่อไฟล์ตามที่กำหนดในโค้ดเพื่อความสอดคล้อง
            print(f"- {f} (โปรดเปลี่ยนชื่อไฟล์ให้ตรงตามชื่อตัวแปรที่กำหนด)")
    else:
        mix_audio_files_2_sources(
            target_file=FILE_TARGET,
            unwanted_file=FILE_UNWANTED,
            output_mixture_path=OUTPUT_MIXTURE,
            output_target_path=OUTPUT_TARGET_GT,
            sr=SAMPLE_RATE,
            weights=WEIGHTS
        )