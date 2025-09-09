import os
import random
import numpy as np
import torch
import transformers

from typing import Sequence, Tuple
from PIL import Image
from utils.qwen_utils import process_vision_info



def get_save_root(BASE_SAVE_ROOT):
    existing_run_folders = []
    if BASE_SAVE_ROOT.is_dir(): # Check if base root is a directory before iterating
        existing_run_folders = [
            d for d in BASE_SAVE_ROOT.iterdir()
            if d.is_dir() and d.name.isdigit() and len(d.name) == 3
        ]

    next_run_number = 0
    if existing_run_folders:
        run_numbers = [int(d.name) for d in existing_run_folders]
        if run_numbers: # Ensure list is not empty
            max_run_number = max(run_numbers)
            next_run_number = max_run_number + 1
            
    SAVE_ROOT = BASE_SAVE_ROOT / f"{next_run_number:03d}"
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    
    return SAVE_ROOT


def prepare_input_for_lm(
    model,
    video_frames: Sequence[Tuple[Image.Image, float]],   # (frame, timestamp)
    processor,
    prompt: str,
    model_name: str = "gemma-3-4b-it",
    target_fps: float = None,
    device: torch.device = None,
    video_path: str = None,
):
    if "gemma" in model_name:
        # 1) Build a single user string with <start_of_image> placeholders
        user_lines = [prompt]
        images = []
        for img, ts in video_frames:
            user_lines.append(f"Frame at {ts:.2f} s: <start_of_image>")
            images.append(img.convert("RGB"))          # ensure 3-channel RGB

        chat_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": "\n".join(user_lines)},
        ]

        # 2) Convert messages to a plain string – *without* tokenising yet
        prompt_str = processor.apply_chat_template(
            chat_messages,
            tokenize=False,            # leave as text for now
            add_generation_prompt=True
        )

        # 3) Tokenise the text and encode the images in one shot
        processor.tokenizer.padding_side = "left"      # gemma quirk
        inputs = processor(
            text=prompt_str,
            images=images,               # raw PIL images here
            padding="longest",
            pad_to_multiple_of=8,        # keeps seq_len % 8 == 0
            return_tensors="pt"
        ).to(model.device)
    elif "Qwen" in model_name:
        # Messages containing the processed video frames and a text query
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_frames,  # Pass the list of PIL Images
                        "max_pixels": 360 * 640,
                        "fps": target_fps,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            fps=target_fps,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
    return inputs


def set_global_seed(seed: int,
                    *,
                    deterministic: bool = True,
                    benchmark: bool = False,
                    warn: bool = True) -> None:
    """
    One-liner to control RNG state across the usual ML stack.

    Parameters
    ----------
    seed : int
        The seed to set everywhere.
    deterministic : bool, default True
        torch.backends.cudnn.deterministic flag.
    benchmark : bool, default False
        torch.backends.cudnn.benchmark flag.  Ignored if `deterministic=True`.
    warn : bool, default True
        Emit a warning if CUDA is not available but asked to set CUDA seeds.
    """
    # 1. Pure-Python RNGs
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch (CPU + all visible GPUs)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif warn:
        print("[set_global_seed] - CUDA not available; GPU seed skipped.")

    # 4. CuDNN behaviour
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = (benchmark and not deterministic)

    # 5. HuggingFace Transformers (wraps PyTorch + sets `random`, `np`
    transformers.set_seed(seed)