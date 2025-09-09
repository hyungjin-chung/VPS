#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

model=gemma-3-4b-it
video_path=entire_003.mp4
num_frames=8

# Baseline
python demo.py \
    --model_name ${model} \
    --video_path ${video_path} \
    --num_frames ${num_frames} \
    --prompt "Summarize the video in one sentence."


# VPS
python demo.py \
    --model_name ${model} \
    --video_path ${video_path} \
    --num_frames ${num_frames} \
    --prompt "Summarize the video in one sentence." \
    --use_vps \
    --num_parallel_inputs 2