INPUT_SCHEMA = {
    'prompt': {
        'type': str,
        'required': True,
    },
    'negative_prompt': {
        'type': str,
        'required': True
    },
    'num_inference_steps': {
        'type': int,
        'required': False,
        'default': 50
    },
    'guidance_scale': {
        'type': float,
        'required': False,
        'default': 7.0
    },
    'width': {
        'type': int,
        'required': True
    },
    'height': {
        'type': int,
        'required': True
    },
    'lora_scale': {
        'type': float,
        'required': False,
        'default': 0.9
    },
    'seed': {
        'type': int,
        'required': False,
        'default': None
    },
    'num_images': {
        'type': int,
        'required': False,
        'default': 1
    },
    'sampler': {
        'type': str,
        'required': False,
        'default': "DPMSolverMultistep"
    },
    'refiner_steps': {
        'type': int,
        'required': False,
        'default': 30
    },
    'use_refiner': {
        'type': bool,
        'required': False,
        'default': True
    },
    'device': {
        'type': str,
        'required': False,
        'default': "cuda"
    },
    'lora_path': {
        'type': str,
        'required': True,
    },
    'base_model_path': {
        'type': str,
        'required': False,
        'default': "SG161222/RealVisXL_V4.0"
    },
    'refiner_model_path': {
        'type': str,
        'required': False,
        'default': "stabilityai/stable-diffusion-xl-refiner-1.0"
    },
    'upscaler_model_path': {
        'type': str,
        'required': False,
        'default': "stabilityai/stable-diffusion-x4-upscaler"
    },
    'upscaler_steps': {
        'type': int,
        'required': False,
        'default': 20
    },
    'denoising_start': {
        'type': float,
        'required': False,
        'default': 0.9
    },
    'upscale_factor': {
        'type': float,
        'required': False,
        'default': 2.0
    },
    'use_upscaler': {
        'type': bool,
        'required': False,
        'default': True
    },
    'negative_embedding_path': {
        'type': str,
        'required': False,
        'default': ""
    }
}
