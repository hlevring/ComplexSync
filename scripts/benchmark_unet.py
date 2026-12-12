"""Isolated UNet and VAE timing for one ComplexSync checkpoint.

Loads the UNet the same way scripts.inference.build_pipeline does, then times
forward calls with CUDA events. Audio embeds use the shape Audio2Feature
builds for a 16-frame window, derived from the Whisper encoder layout rather
than a hard-coded sequence length.

Usage (from the repo root, with the ComplexSync venv):

    python -m scripts.benchmark_unet --model_type stage3 --json /path/out.json
"""

import argparse
import json
import os

import torch
from diffusers import AutoencoderKL
from omegaconf import OmegaConf

from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature

NUM_FRAMES = 16
LATENT_SIZE = 64


def _percentile(values, q):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _summary(times_ms):
    return {
        "mean": sum(times_ms) / len(times_ms),
        "median": _percentile(times_ms, 0.5),
        "p90": _percentile(times_ms, 0.9),
        "min": min(times_ms),
        "max": max(times_ms),
        "n": len(times_ms),
    }


def time_calls(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def audio_chunk_shape(model_root, cross_attention_dim, audio_feat_length, fps):
    """Shape of one per-frame Whisper chunk, as feature2chunks would stack it.

    audio2feat stacks the encoder input plus every encoder block
    (include_embeddings) and transposes to (time, n_audio_layer + 1, n_state).
    get_sliced_feature then windows that with audio_feat_length, which is what
    the pipeline stacks across 16 frames.
    """
    whisper_files = {768: "whisper/small.pt", 384: "whisper/tiny.pt"}
    if cross_attention_dim not in whisper_files:
        raise NotImplementedError("cross_attention_dim must be 768 or 384")
    audio = Audio2Feature(
        model_path=os.path.join(model_root, whisper_files[cross_attention_dim]),
        device="cuda",
        num_frames=NUM_FRAMES,
        audio_feat_length=list(audio_feat_length),
    )
    per_step_rank = audio.model.dims.n_audio_layer + 1
    per_step = torch.zeros(128, per_step_rank, audio.model.dims.n_audio_state)
    chunk, _selected = audio.get_sliced_feature(per_step, vid_idx=10, fps=fps)
    shape = tuple(int(v) for v in chunk.shape)
    del audio
    torch.cuda.empty_cache()
    return shape


def sdp_backends():
    cuda = torch.backends.cuda
    info = {
        "flash_sdp": bool(cuda.flash_sdp_enabled()),
        "mem_efficient_sdp": bool(cuda.mem_efficient_sdp_enabled()),
        "math_sdp": bool(cuda.math_sdp_enabled()),
        "attention": "scaled_dot_product_attention",
    }
    cudnn_sdp = getattr(cuda, "cudnn_sdp_enabled", None)
    if cudnn_sdp is not None:
        info["cudnn_sdp"] = bool(cudnn_sdp())
    return info


def load_unet(config, ckpt_path, dtype):
    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        ckpt_path,
        device="cpu",
    )
    return unet.to(dtype=dtype, device="cuda").eval()


def load_vae(model_root, dtype):
    vae = AutoencoderKL.from_pretrained(
        os.path.join(model_root, "sd-vae-ft-mse"), torch_dtype=dtype
    )
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    return vae.to("cuda").eval()


def bench_unet(unet, batch, motion_switchs, audio_shape, dtype, warmup, iters, matches_inference):
    num_frames = NUM_FRAMES
    sample = torch.randn(batch, 13, num_frames, LATENT_SIZE, LATENT_SIZE, device="cuda", dtype=dtype)
    # The pipeline stacks one (seq, dim) chunk per frame, then concatenates the
    # CFG copies on that axis, so the audio batch is batch * num_frames.
    audio = torch.randn(batch * num_frames, audio_shape[0], audio_shape[1], device="cuda", dtype=dtype)
    motion = torch.tensor(motion_switchs, device="cuda", dtype=dtype)
    timestep = 999

    def call():
        with torch.no_grad():
            unet(sample, timestep, encoder_hidden_states=audio, motion_switchs=motion).sample

    times = time_calls(call, warmup, iters)
    summary = _summary(times)
    summary["ms_per_output_frame_median"] = summary["median"] / num_frames
    return {
        "batch": batch,
        "motion_switchs": list(motion_switchs),
        "matches_inference": matches_inference,
        "input_shape": list(sample.shape),
        "audio_shape": list(audio.shape),
        "timestep": timestep,
        "ms": summary,
    }


def bench_vae(vae, dtype, warmup, iters):
    images = torch.randn(NUM_FRAMES, 3, 512, 512, device="cuda", dtype=dtype)
    latents = torch.randn(NUM_FRAMES, 4, LATENT_SIZE, LATENT_SIZE, device="cuda", dtype=dtype)

    def encode():
        with torch.no_grad():
            vae.encode(images).latent_dist.sample()

    def decode():
        with torch.no_grad():
            vae.decode(latents).sample

    encode_ms = _summary(time_calls(encode, warmup, iters))
    decode_ms = _summary(time_calls(decode, warmup, iters))
    encode_ms["ms_per_frame_median"] = encode_ms["median"] / NUM_FRAMES
    decode_ms["ms_per_frame_median"] = decode_ms["median"] / NUM_FRAMES
    return {
        "encode_16x3x512x512": encode_ms,
        "decode_16x4x64x64": decode_ms,
    }


def cases_for(model_type):
    if model_type == "stage3":
        return [
            (1, [1], True),
            (3, [1, 1, 1], False),
        ]
    return [
        (3, [0, 0, 1], True),
        (1, [1], False),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["stage1", "stage3"], required=True)
    parser.add_argument("--unet_config_path", default=None)
    parser.add_argument("--inference_ckpt_path", default=None)
    parser.add_argument("--model_root", default=os.environ.get("MODEL_ROOT", "models"))
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cudnn_benchmark", action="store_true")
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device_name = torch.cuda.get_device_name(0)
    print(f"TIMING device {device_name}")
    if "RTX 3090" not in device_name:
        raise SystemExit(f"Refusing to benchmark on {device_name}; expected RTX 3090")

    if args.unet_config_path is None:
        args.unet_config_path = f"configs/unet/inference_{args.model_type}.yaml"
    if args.inference_ckpt_path is None:
        args.inference_ckpt_path = os.path.join(args.model_root, f"{args.model_type}.pt")

    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    dtype = torch.float16
    config = OmegaConf.load(args.unet_config_path)

    chunk_shape = audio_chunk_shape(
        args.model_root,
        int(config.model.cross_attention_dim),
        config.data.audio_feat_length,
        int(config.data.video_fps),
    )
    print(f"audio chunk shape {chunk_shape} (seq, dim) for one frame")

    vae = load_vae(args.model_root, dtype)
    print("timing VAE")
    vae_result = bench_vae(vae, dtype, args.warmup, args.iters)
    del vae
    torch.cuda.empty_cache()

    unet = load_unet(config, args.inference_ckpt_path, dtype)
    unet_results = []
    for batch, motion, matches in cases_for(args.model_type):
        label = "inference" if matches else "extra batch"
        print(f"timing UNet B={batch} motion={motion} ({label})")
        unet_results.append(
            bench_unet(unet, batch, motion, chunk_shape, dtype, args.warmup, args.iters, matches)
        )
    del unet
    torch.cuda.empty_cache()

    payload = {
        "device": device_name,
        "model_type": args.model_type,
        "checkpoint": args.inference_ckpt_path,
        "config": args.unet_config_path,
        "dtype": "float16",
        "cudnn_benchmark": bool(args.cudnn_benchmark),
        "sdp": sdp_backends(),
        "audio_chunk_shape": list(chunk_shape),
        "warmup": args.warmup,
        "iters": args.iters,
        "vae": vae_result,
        "unet": unet_results,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_path:
        parent = os.path.dirname(os.path.abspath(args.json_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.write("\n")
        print(f"wrote {args.json_path}")


if __name__ == "__main__":
    main()
