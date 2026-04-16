import json
import os
import random
import sys
import time
import logging
import gc
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Value, Lock
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_MAX_PIXELS   = 401408     # 512 * 28 * 28
VIDEO_TOTAL_PIXELS = 20070400   # 512 * 28 * 28 * 50
USE_AUDIO_IN_VIDEO = True
os.environ['VIDEO_MAX_PIXELS'] = str(VIDEO_TOTAL_PIXELS)
script_dir = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Model type identifiers
# ---------------------------------------------------------------------------
MT_AUTO        = "auto"
MT_QWEN25_OMNI = "qwen2_5_omni"   # Qwen2.5-Omni (audio + video)
MT_QWEN2_VL    = "qwen2_vl"       # Qwen2-VL (video only, no audio)
MT_LLAVA_VIDEO = "llava_next_video"  # LLaVA-NeXT-Video (frame-based)
MT_GENERIC     = "generic"        # Any VLM via AutoModelForVision2Seq (frame-based)

# Default system prompt per model family
SYSTEM_PROMPTS = {
    MT_QWEN25_OMNI: (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    ),
    MT_QWEN2_VL:    "You are a helpful assistant.",
    MT_LLAVA_VIDEO: "",   # LLaVA variants embed the role via chat template, no explicit system
    MT_GENERIC:     "You are a helpful assistant.",
}

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------
PROMPT_LIST = [
    "Provide a comprehensive description of all the content in the video, leaving out no details. Be sure to include as much of the audio information as possible, and ensure that your descriptions of the audio and video are closely aligned.",
    "Thoroughly describe everything in the video, capturing every detail. Include as much information from the audio as possible, and ensure that the descriptions of both audio and video are well-coordinated.",
    "Please describe all the information in the video without sparing every detail in it. As you describe, you should also describe as much of the information in the audio as possible, and pay attention to the synchronization between the audio and video descriptions.",
    "Offer a detailed description of the video, making sure to include every detail. Also, incorporate as much information from the audio as you can, and ensure that your descriptions of the audio and video are in sync.",
    "Describe every aspect of the video in full detail, covering all the information it contains. Additionally, include as much of the audio content as you can, and make sure your descriptions of the audio and video are synchronized.",
    "Please provide a thorough description of all the content in the video, including every detail. As you describe, ensure that you also cover as much information from the audio as possible, and be mindful of the synchronization between the audio and video as you do so.",
    "Give a detailed account of everything in the video, capturing all the specifics. While doing so, also include as much information from the audio as possible, ensuring that the descriptions of audio and video are well-synchronized."
]


# ---------------------------------------------------------------------------
# Model type auto-detection
# ---------------------------------------------------------------------------
def detect_model_type(model_path: str) -> str:
    """Infer model family from config.json inside the model directory."""
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            mt    = cfg.get("model_type", "").lower()
            archs = " ".join(cfg.get("architectures", [])).lower()
            if mt == "qwen2_5_omni" or "qwen2_5omni" in archs:
                return MT_QWEN25_OMNI
            if mt == "qwen2_vl" or "qwen2vl" in archs:
                return MT_QWEN2_VL
            if mt in ("llava_next_video", "llava-next-video") or "llavanextvideo" in archs:
                return MT_LLAVA_VIDEO
        except Exception:
            pass
    return MT_GENERIC


# ---------------------------------------------------------------------------
# Video frame extraction (for frame-based models)
# ---------------------------------------------------------------------------
def extract_video_frames(video_path: str, num_frames: int = 8):
    """Return list of PIL.Image objects sampled evenly from the video.
    Tries PyAV first, falls back to OpenCV.
    """
    import PIL.Image

    # --- Try PyAV ---
    try:
        import av
        container = av.open(video_path)
        stream    = container.streams.video[0]
        total     = stream.frames
        if total == 0:
            # Fallback: decode all frames first
            all_frames = list(container.decode(video=0))
            total = len(all_frames)
            indices = set(np.linspace(0, total - 1, num_frames, dtype=int).tolist())
            return [PIL.Image.fromarray(f.to_ndarray(format="rgb24"))
                    for i, f in enumerate(all_frames) if i in indices]
        indices = set(np.linspace(0, total - 1, num_frames, dtype=int).tolist())
        frames = []
        container.seek(0)
        for i, frame in enumerate(container.decode(video=0)):
            if i > max(indices):
                break
            if i in indices:
                frames.append(PIL.Image.fromarray(frame.to_ndarray(format="rgb24")))
        return frames
    except ImportError:
        pass

    # --- Fallback: OpenCV ---
    import cv2
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def get_args():
    """Parse command line arguments"""
    import argparse
    parser = argparse.ArgumentParser(description='Video Captioning with Multi-GPU Support (multi-model)')
    parser.add_argument('--video_dir',   type=str, default='VidCapBench/videos',
                        help='Directory containing video files')
    parser.add_argument('--model_path',  type=str, default='Model/ASID-Captioner-3B',
                        help='Path to the model checkpoint')
    parser.add_argument('--model_type',  type=str, default=MT_AUTO,
                        choices=[MT_AUTO, MT_QWEN25_OMNI, MT_QWEN2_VL, MT_LLAVA_VIDEO, MT_GENERIC],
                        help='Model architecture family (default: auto-detect from config.json)')
    parser.add_argument('--num_frames',  type=int, default=8,
                        help='Number of frames to sample for frame-based models (llava_next_video / generic)')
    parser.add_argument('--result_dir',  type=str, default="./output/",
                        help="Directory to save results")
    parser.add_argument("--batch_size",  type=int, default=1,  help="Batch size per GPU")
    parser.add_argument("--num_gpus",    type=int, default=8,  help="Number of GPUs to use")
    parser.add_argument("--resume",      action="store_true",  help="Resume from checkpoint")
    return parser.parse_args()


class VideoCaptionDataset(Dataset):
    """Dataset class for video captioning task"""
    def __init__(self, work_items):
        self.work_items = work_items

    def __len__(self):
        return len(self.work_items)

    def __getitem__(self, idx):
        item = self.work_items[idx]
        prompt = random.choice(PROMPT_LIST)
        return {
            'video_path': item['video_path'],
            'prompt':     prompt,
            'video_id':   item['video_id'],
        }


def collate_fn(batch):
    return batch


def setup_logger(rank, log_dir):
    logger = logging.getLogger(f"worker_{rank}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        log_file = os.path.join(log_dir, f"worker_{rank}.log")
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s'))
        logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# Model loading  (dispatch by model_type)
# ---------------------------------------------------------------------------
def load_model_and_processor(model_path: str, device: str, model_type: str):
    """Load model and processor for the given model family."""
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map=device,
    )

    if model_type == MT_QWEN25_OMNI:
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path, attn_implementation="flash_attention_2", **common_kwargs
        )
        model.disable_talker()
        processor = Qwen2_5OmniProcessor.from_pretrained(model_path)

    elif model_type == MT_QWEN2_VL:
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, attn_implementation="flash_attention_2", **common_kwargs
        )
        processor = AutoProcessor.from_pretrained(model_path)

    elif model_type == MT_LLAVA_VIDEO:
        from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor
        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_path, **common_kwargs
        )
        processor = LlavaNextVideoProcessor.from_pretrained(model_path)

    else:  # MT_GENERIC — any VLM registered under AutoModelForVision2Seq
        from transformers import AutoModelForVision2Seq, AutoProcessor
        model = AutoModelForVision2Seq.from_pretrained(model_path, **common_kwargs)
        processor = AutoProcessor.from_pretrained(model_path)

    model.eval()
    return model, processor


# ---------------------------------------------------------------------------
# Qwen2.5-Omni: audio-fallback helper
# ---------------------------------------------------------------------------
def _build_qwen25omni_inputs(conversation, processor, device, model):
    """Process Qwen2.5-Omni inputs; fall back to video-only if no audio track."""
    from qwen_omni_utils import process_mm_info
    use_audio = USE_AUDIO_IN_VIDEO
    try:
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
    except AssertionError as e:
        if use_audio and "Video must has audio track" in str(e):
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            use_audio = False
        else:
            raise
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio,
    )
    return inputs.to(device).to(model.dtype), use_audio


# ---------------------------------------------------------------------------
# Caption generation (dispatch by model_type)
# ---------------------------------------------------------------------------
def generate_caption(model, processor, file_path: str, prompt: str,
                     device: str, model_type: str, num_frames: int = 8):
    """Generate a caption for one video.

    Returns (caption: str, used_audio: bool).
    `used_audio` is always False for non-Qwen2.5-Omni models.
    """
    sys_text = SYSTEM_PROMPTS[model_type]

    # ------------------------------------------------------------------ #
    # Qwen2.5-Omni  (audio + video, proprietary processor)
    # ------------------------------------------------------------------ #
    if model_type == MT_QWEN25_OMNI:
        conversation = []
        if sys_text:
            conversation.append({"role": "system",
                                  "content": [{"type": "text", "text": sys_text}]})
        conversation.append({
            "role": "user",
            "content": [
                {"type": "video", "video": file_path,
                 "total_pixels": VIDEO_TOTAL_PIXELS, "max_pixels": VIDEO_MAX_PIXELS},
                {"type": "text", "text": prompt},
            ],
        })
        inputs, use_audio = _build_qwen25omni_inputs(conversation, processor, device, model)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                use_audio_in_video=use_audio,
                do_sample=False,
                thinker_max_new_tokens=4096,
                repetition_penalty=1.1,
                use_cache=True,
            )
        full_text = processor.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        caption = full_text.split("\nassistant\n")[-1].strip()
        return caption, use_audio

    # ------------------------------------------------------------------ #
    # Qwen2-VL  (video, no audio)
    # ------------------------------------------------------------------ #
    if model_type == MT_QWEN2_VL:
        from qwen_vl_utils import process_vision_info
        conversation = []
        if sys_text:
            conversation.append({"role": "system",
                                  "content": [{"type": "text", "text": sys_text}]})
        conversation.append({
            "role": "user",
            "content": [
                {"type": "video", "video": file_path,
                 "total_pixels": VIDEO_TOTAL_PIXELS, "max_pixels": VIDEO_MAX_PIXELS},
                {"type": "text", "text": prompt},
            ],
        })
        text_prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        image_inputs, video_inputs = process_vision_info(conversation)
        inputs = processor(
            text=[text_prompt], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=4096,
                                        do_sample=False, repetition_penalty=1.1)
        generated = [ids[len(in_ids):]
                     for in_ids, ids in zip(inputs.input_ids, output_ids)]
        caption = processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return caption, False

    # ------------------------------------------------------------------ #
    # LLaVA-NeXT-Video  (frame-based)
    # ------------------------------------------------------------------ #
    if model_type == MT_LLAVA_VIDEO:
        frames = extract_video_frames(file_path, num_frames=num_frames)
        frames_np = np.stack([np.array(f) for f in frames])  # (T, H, W, C)
        conversation = [
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": prompt}],
            }
        ]
        text_prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        inputs = processor(
            text=text_prompt, videos=[frames_np],
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=4096,
                                        do_sample=False, repetition_penalty=1.1)
        generated = output_ids[:, inputs.input_ids.shape[1]:]
        caption = processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return caption, False

    # ------------------------------------------------------------------ #
    # Generic VLM  (frames as multiple image slots)
    # ------------------------------------------------------------------ #
    frames = extract_video_frames(file_path, num_frames=num_frames)
    # Build a conversation with one image slot per frame
    image_contents = [{"type": "image"} for _ in frames]
    content = image_contents + [{"type": "text", "text": prompt}]
    conversation = []
    if sys_text:
        conversation.append({"role": "system",
                              "content": [{"type": "text", "text": sys_text}]})
    conversation.append({"role": "user", "content": content})
    text_prompt = processor.apply_chat_template(
        conversation, add_generation_prompt=True
    )
    inputs = processor(
        text=text_prompt, images=frames,
        padding=True, return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=4096,
                                    do_sample=False, repetition_penalty=1.1)
    generated = output_ids[:, inputs.input_ids.shape[1]:]
    caption = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    return caption, False


def worker_proc(rank, gpu_id, model_path, model_type, work_items,
                tmp_out_path, counter, lock, log_dir, args):
    """Worker process function for multi-GPU processing"""
    logger = setup_logger(rank, log_dir)
    logger.info(f"Worker {rank} started on GPU {gpu_id}, model_type={model_type}, PID={os.getpid()}")

    device = f"cuda:{gpu_id}"
    try:
        model, processor = load_model_and_processor(model_path, device, model_type)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        return

    dataset   = VideoCaptionDataset(work_items)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2,
    )

    processed_items = set()
    if args.resume and os.path.exists(tmp_out_path):
        try:
            with open(tmp_out_path, 'r', encoding='utf-8') as f:
                for line in f:
                    processed_items.add(json.loads(line)['video_id'])
            logger.info(f"Resumed {len(processed_items)} processed items")
        except Exception as e:
            logger.warning(f"Failed to load resume data: {e}")

    fout = open(tmp_out_path, 'a', encoding='utf-8')
    try:
        for batch in tqdm(dataloader, desc=f"Worker {rank}", position=rank):
            for item in batch:
                video_id = item['video_id']
                if video_id in processed_items:
                    logger.info(f"Skipping already processed video: {video_id}")
                    continue
                try:
                    caption, used_audio = generate_caption(
                        model, processor,
                        item['video_path'], item['prompt'],
                        device, model_type, num_frames=args.num_frames,
                    )
                    if USE_AUDIO_IN_VIDEO and model_type == MT_QWEN25_OMNI and not used_audio:
                        logger.warning(f"No audio track detected for {video_id}, used video-only mode")

                    result = {
                        'video_id':            video_id,
                        'video_path':          item['video_path'],
                        'prompt':              item['prompt'],
                        'model_type':          model_type,
                        'used_audio_in_video': used_audio,
                        'caption':             caption,
                        'timestamp':           time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    fout.write(json.dumps(result, ensure_ascii=False) + '\n')
                    fout.flush()
                    with lock:
                        counter.value += 1
                except Exception as e:
                    logger.error(f"Error processing {video_id}: {e}", exc_info=True)

        logger.info(f"Worker {rank} finished.")
    finally:
        fout.close()
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


def get_video_files(video_dir):
    """Get all video files from directory (supports common video extensions)"""
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')
    video_files = []
    for filename in os.listdir(video_dir):
        if filename.lower().endswith(video_extensions):
            video_path = os.path.abspath(os.path.join(video_dir, filename))
            video_id = os.path.splitext(filename)[0] 
            video_files.append({
                'video_path': video_path,
                'video_id': video_id
            })
    return video_files


def get_completed_items(fout_path):
    """Get IDs of completed videos for resume functionality"""
    completed = set()
    if os.path.exists(fout_path):
        with open(fout_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    completed.add(data['video_id'])
                except Exception as e:
                    print(f"Warning: Invalid line in {fout_path}: {line.strip()}")
    return completed


def split_work_items(work_items, num_gpus, completed_items):
    """Split work items across GPUs, excluding completed items"""
    filtered = [item for item in work_items if item['video_id'] not in completed_items]
    chunks = []
    for i in range(num_gpus):
        chunks.append(filtered[i::num_gpus])  # Even split across GPUs
    return chunks


def merge_results(tmp_files, final_path):
    """Merge all temporary result files into final output"""
    with open(final_path, 'a', encoding='utf-8') as fout:
        for tmp in tmp_files:
            if os.path.exists(tmp):
                with open(tmp, 'r', encoding='utf-8') as fin:
                    for line in fin:
                        fout.write(line)
                os.remove(tmp)  # Clean up temporary files


def main():
    """Main function for multi-GPU video captioning"""
    args = get_args()

    # Resolve model type (may be 'auto')
    if args.model_type == MT_AUTO:
        args.model_type = detect_model_type(args.model_path)
        print(f"Auto-detected model type: {args.model_type}")
    else:
        print(f"Using specified model type: {args.model_type}")

    os.makedirs(args.result_dir, exist_ok=True)
    log_dir = os.path.join(args.result_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    print(f"Scanning video directory: {args.video_dir}")
    work_items = get_video_files(args.video_dir)
    total_videos = len(work_items)
    print(f"Found {total_videos} video files")
    if total_videos == 0:
        print("No video files found. Exiting.")
        return

    fout_path       = os.path.join(args.result_dir, "model_caption.jsonl")
    completed_items = get_completed_items(fout_path)
    print(f"Found {len(completed_items)} already processed videos")

    num_gpus    = min(args.num_gpus, torch.cuda.device_count())
    print(f"Using {num_gpus} GPUs")
    work_chunks = split_work_items(work_items, num_gpus, completed_items)
    total_remaining = sum(len(c) for c in work_chunks)
    print(f"Remaining videos to process: {total_remaining}")
    if total_remaining == 0:
        print("All videos already processed. Exiting.")
        return

    tmp_files = [
        os.path.join(args.result_dir, f"tmp_captions_part{rank}.jsonl")
        for rank in range(num_gpus)
    ]

    counter = Value('i', 0)
    lock    = Lock()

    processes = []
    for rank in range(num_gpus):
        if len(work_chunks[rank]) == 0:
            print(f"No work for GPU {rank}, skipping...")
            continue
        p = mp.Process(
            target=worker_proc,
            args=(
                rank, rank,
                args.model_path, args.model_type,
                work_chunks[rank],
                tmp_files[rank],
                counter, lock, log_dir, args,
            ),
            name=f"worker_{rank}",
        )
        p.start()
        processes.append(p)

    with tqdm(total=total_remaining, desc="Total Progress") as pbar:
        last_count = 0
        while True:
            with lock:
                current = counter.value
            if current > last_count:
                pbar.update(current - last_count)
                last_count = current
            if current >= total_remaining:
                break
            if all(not p.is_alive() for p in processes):
                break
            time.sleep(1)

    for p in processes:
        p.join()

    print("Merging results...")
    merge_results(tmp_files, fout_path)
    print(f"Final results saved to {fout_path}")


if __name__ == '__main__':
    # Use spawn start method for CUDA compatibility
    mp.set_start_method('spawn', force=True)
    main()
