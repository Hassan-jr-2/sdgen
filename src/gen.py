import torch
from diffusers import (
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
    DPMSolverSinglestepScheduler
)
import requests
import os
from tqdm import tqdm
import base64
from io import BytesIO

def download_file(url, filename):
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024  # 1 KB

    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(block_size):
            size = file.write(data)
            progress_bar.update(size)

def generate_image(
    prompt,
    negative_prompt="",
    num_inference_steps=50,
    guidance_scale=7,
    width=1024,
    height=1024,
    lora_scale=0.9,
    seed=None,
    num_images=1,
    sampler="DPMSolverMultistep",
    refiner_steps=30,
    use_refiner=True,
    device="cuda",
    lora_path="https://pub-55d1b9b678e8431b8b34dc396ea4bf73.r2.dev/model/hassanjr001.safetensors",
    base_model_path="SG161222/RealVisXL_V4.0",
    refiner_model_path="stabilityai/stable-diffusion-xl-refiner-1.0",
    upscaler_model_path="stabilityai/sd-x2-latent-upscaler",
    upscaler_steps=20,
    denoising_start=0.9,
    upscale_factor=2.0,
    use_upscaler=True,
    negative_embedding_path = "/teamspace/studios/this_studio/easynegative.safetensors"
):
    # Set up the device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Falling back to CPU.")
        device = "cpu"

    # Download the LoRA model
    lora_filename = "downloaded_lora_model.safetensors"
    print(f"Downloading LoRA model from {lora_path}")
    download_file(lora_path, lora_filename)
    print(f"LoRA model downloaded as {lora_filename}")

    # Load the base model
    pipe = DiffusionPipeline.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        variant="fp16" if device == "cuda" else None,
        use_safetensors=True
    )
    pipe = pipe.to(device)

    # Enable xformers for memory efficiency
    pipe.enable_xformers_memory_efficient_attention()

    # Load and fuse the LoRA model
    pipe.load_lora_weights(lora_filename)
    pipe.fuse_lora(lora_scale)

    # Set up the sampler
    if sampler == "DPMSolverMultistep":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True
        )
    elif sampler == "DDIM":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    elif sampler == "DPMSolverSinglestepScheduler":
        pipe.scheduler = DPMSolverSinglestepScheduler.from_config(
            pipe.scheduler.config,
        )

    # Set up the refiner if requested
    if use_refiner:
        refiner = DiffusionPipeline.from_pretrained(
            refiner_model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            variant="fp16" if device == "cuda" else None,
            use_safetensors=True
        )
        refiner.enable_xformers_memory_efficient_attention()
        refiner = refiner.to(device)

    # Set up the upscaler
    if use_upscaler:
        upscaler = DiffusionPipeline.from_pretrained(
            upscaler_model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        upscaler.enable_xformers_memory_efficient_attention()
        upscaler = upscaler.to(device)

    # Set the seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = None

    result = {
        "parameters": {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "width": width,
            "height": height,
            "lora_scale": lora_scale,
            "seed": seed,
            "num_images": num_images,
            "sampler": sampler,
            "use_refiner": use_refiner,
            "refiner_steps": refiner_steps,
            "use_upscaler": use_upscaler,
            "upscaler_steps": upscaler_steps,
            "denoising_start": denoising_start,
            "upscale_factor": upscale_factor,
        },
        "images": []
    }

    # Generate the image(s)
    for i in range(num_images):
        # Base model inference
        print("Generating initial image...")
        latents = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
            cross_attention_kwargs={"scale": 0.9},
        ).images

        # Refiner
        if use_refiner:
            print("Refining image...")
            refined_img = refiner(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=refiner_steps,
                guidance_scale=guidance_scale,
                image=latents,
                denoising_start=denoising_start,
                generator=generator,
            ).images[0]
        else:
            refined_img = latents[0]

        # Upscale
        if use_upscaler:
            print("Upscaling image...")
            low_res_image = refined_img.resize((int(width/2), int(height/2)))
            upscaled_img = upscaler(
                prompt=prompt,
                image=low_res_image,
                num_inference_steps=upscaler_steps,
                guidance_scale=0,
                generator=generator,
            ).images[0]
            final_img = upscaled_img
        else:
            final_img = refined_img

        # Convert image to base64
        buffered = BytesIO()
        final_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        result["images"].append(img_str)

    # Clean up
    torch.cuda.empty_cache()

    # Remove the downloaded LoRA file
    os.remove(lora_filename)
    print(f"Removed temporary LoRA file: {lora_filename}")

    return result