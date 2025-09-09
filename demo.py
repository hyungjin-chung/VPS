import torch
import argparse

from transformers import AutoProcessor, AutoTokenizer
from pathlib import Path

from custom_models.custom_qwen2_5 import CustomQwen2_5_VLForConditionalGeneration
from custom_models.custom_gemma3 import CustomGemma3ForConditionalGeneration
from custom_models.internvl3.modeling_internvl_chat import InternVLChatModel

from utils.video_utils import extract_frames, load_video
from utils.extra_utils import get_save_root, prepare_input_for_lm, set_global_seed



def main(args):
    set_global_seed(args.seed)
    PROMPT = args.prompt

    model_name = args.model_name
    if "qwen" in model_name.lower():
        from utils.qwen_vl_sample import set_sampling_fn
        set_sampling_fn()
        model_id = f"Qwen/{model_name}"
        model = CustomQwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"
    elif "gemma" in model_name.lower():
        from utils.gemma3_sample import set_sampling_fn
        set_sampling_fn()
        model_id = f"google/{model_name}"
        model = CustomGemma3ForConditionalGeneration.from_pretrained(
            model_id, device_map="auto", torch_dtype=torch.bfloat16,
        ).eval()
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"
    elif "internvl" in model_name.lower():
        from utils.internvl3_sample import set_sampling_fn
        set_sampling_fn()
        model_id = f"OpenGVLab/{model_name}"
        model = InternVLChatModel.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto",
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            use_fast=False,
        )
        generation_config = dict(max_new_tokens=128, do_sample=True)
    else:
        model_id = model_name

    # Video file.
    DATA_ROOT = Path(args.data_path)
    fpath = args.video_path
    video_path = DATA_ROOT / fpath
    num_frames = args.num_frames

    # Make new directory for every new run
    BASE_SAVE_ROOT = Path(f"./results/demo/{model_name}/{fpath[:-4]}/Nframe_{num_frames}")
    BASE_SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    SAVE_ROOT = get_save_root(BASE_SAVE_ROOT)
    print(f"Results for this run will be saved in: {SAVE_ROOT}")

    """
    1. Prepare parallel frames
    """
    # For internvl3, vps is used internally within the model.
    if not "internvl" in model_name.lower():
        video_frames, target_fps, step = extract_frames(
            str(video_path), 
            nframes=num_frames, 
            model_name=model_name,
        )

        # Prepare base input
        inputs = prepare_input_for_lm(model, video_frames, processor, PROMPT, model_name=model_name, target_fps=target_fps)
        input_length = inputs["input_ids"].shape[-1]
        if args.use_vps:
            parallel_inputs_list = []
            additional_video_frames_list = []
            ssteps = step // (args.num_parallel_inputs + 1)
            offsets = [i * ssteps for i in range(1, args.num_parallel_inputs + 1)]
            for offset in offsets:
                additional_video_frames, _, _ = extract_frames(
                    str(video_path), 
                    nframes=num_frames, 
                    offset=int(offset), 
                    verbose=True,
                    model_name=model_name,
                )
                additional_video_frames_list.append(additional_video_frames)
            for additional_video_frames in additional_video_frames_list:
                additional_inputs = prepare_input_for_lm(
                    model, 
                    additional_video_frames, 
                    processor, 
                    PROMPT, 
                    model_name=model_name, 
                    target_fps=target_fps,
                )
                parallel_inputs_list.append(additional_inputs)
    
    """
    2. Generate response
    """
    if not "internvl" in model_name.lower():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            use_vps=args.use_vps,
            parallel_inputs_list=parallel_inputs_list if args.use_vps else None,
        )
        output = output[0][input_length:]
        response = processor.decode(output, skip_special_tokens=True)
    else:
        pixel_values, num_patches_list, step = load_video(str(video_path), num_segments=num_frames)
        pixel_values = pixel_values.to(torch.bfloat16).to(model.device)
        video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])
        question = video_prefix + PROMPT

        response, _ = model.chat(
            tokenizer, 
            pixel_values, 
            question, 
            generation_config,
            num_patches_list=num_patches_list, 
            history=None, 
            return_history=True,
            user_args=args,
            step=step,
            video_path=video_path,
        )
    print(response)

    with open(SAVE_ROOT / "prompt.md", "w") as f:
        f.write(PROMPT)
        
    with open(SAVE_ROOT / f"response.md", "w") as f:
        f.write(response)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--model_name", type=str, default="Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data_path", type=str, default="./examples")
    parser.add_argument("--video_path", type=str, default="0013_kai_house_move2_231219_resized.mp4")
    
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--prompt", type=str, default="Summarize the video in one sentence.")
    
    # Parallel decoding methods
    parser.add_argument("--use_vps", action="store_true", default=False)
    parser.add_argument("--num_parallel_inputs", type=int, default=1)
    args = parser.parse_args()
    main(args)