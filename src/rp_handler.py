import os
import base64
import concurrent.futures
import torch
import runpod
from runpod.serverless.utils import rp_upload, rp_cleanup
from runpod.serverless.utils.rp_validator import validate
from rp_schemas import INPUT_SCHEMA
from gen import generate_image  # Import your generate_image function

torch.cuda.empty_cache()

# ------------------------------- Model Handler ------------------------------ #

class ModelHandler:
    def __init__(self):
        self.load_models()

    def load_models(self):
        pass  # Since your generate_image function downloads models, this is not needed

MODELS = ModelHandler()

# ---------------------------------- Helper ---------------------------------- #

def _save_and_upload_images(images, job_id):
    os.makedirs(f"/{job_id}", exist_ok=True)
    image_urls = []
    for index, image in enumerate(images):
        image_path = os.path.join(f"/{job_id}", f"{index}.png")
        with open(image_path, "wb") as f:
            f.write(base64.b64decode(image))

        if os.environ.get('BUCKET_ENDPOINT_URL', False):
            image_url = rp_upload.upload_image(job_id, image_path)
            image_urls.append(image_url)
        else:
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode("utf-8")
                image_urls.append(f"data:image/png;base64,{image_data}")

    rp_cleanup.clean([f"/{job_id}"])
    return image_urls

@torch.inference_mode()
def generate_image_handler(job):
    '''
    Generate an image from text using your Model
    '''
    job_input = job["input"]

    # Input validation
    validated_input = validate(job_input, INPUT_SCHEMA)

    if 'errors' in validated_input:
        return {"error": validated_input['errors']}
    job_input = validated_input['validated_input']

    # Call your generate_image function
    result = generate_image(
        prompt=job_input['prompt'],
        negative_prompt=job_input['negative_prompt'],
        num_inference_steps=job_input['num_inference_steps'],
        guidance_scale=job_input['guidance_scale'],
        width=job_input['width'],
        height=job_input['height'],
        lora_scale=job_input['lora_scale'],
        seed=job_input['seed'],
        num_images=job_input['num_images'],
        sampler=job_input['sampler'],
        refiner_steps=job_input['refiner_steps'],
        use_refiner=job_input['use_refiner'],
        device=job_input['device'],
        lora_path=job_input['lora_path'],
        base_model_path=job_input['base_model_path'],
        refiner_model_path=job_input['refiner_model_path'],
        upscaler_model_path=job_input['upscaler_model_path'],
        upscaler_steps=job_input['upscaler_steps'],
        denoising_start=job_input['denoising_start'],
        upscale_factor=job_input['upscale_factor'],
        use_upscaler=job_input['use_upscaler'],
        negative_embedding_path=job_input['negative_embedding_path'],
    )
    image_urls = _save_and_upload_images(result["images"], job['id'])

    results = {
        "images": image_urls,
        "parameters": result["parameters"]
    }

    return results

runpod.serverless.start({"handler": generate_image_handler})
 