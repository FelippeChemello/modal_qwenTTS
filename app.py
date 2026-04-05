import modal

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
CACHE_DIR = "/cache"


def download_model():
    from huggingface_hub import snapshot_download

    print("Downloading model...")
    snapshot_download(
        repo_id=MODEL_NAME,
        cache_dir=CACHE_DIR,
    )
    print("Model downloaded.")


hf_cache = modal.Volume.from_name("hf_hub_cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "portaudio19-dev", "libsox-dev")
    .uv_pip_install(
        "fastapi",
        "uvicorn[standard]",
        "python-dotenv",
        "requests",
        "huggingface_hub",
        "qwen-tts",
    )
    .env({"HF_HOME": CACHE_DIR, "HF_HUB_CACHE": CACHE_DIR})
    .run_function(download_model, volumes={CACHE_DIR: hf_cache})
    .add_local_dir("./voices", "/app/voices")
)

app = modal.App("qwen-tts")

with image.imports():
    import os
    from pydantic import BaseModel
    from typing import List
    from fastapi import Header
    from fastapi.responses import Response, JSONResponse

class SynthesizeRequest(BaseModel):
    text: str
    voice: str


class TTSRequest(BaseModel):
    synthesize: List[SynthesizeRequest]


@app.cls(
    gpu="L4",
    image=image,
    timeout=1800,
    secrets=[modal.Secret.from_name("qwen-tts-secret")],
    volumes={CACHE_DIR: hf_cache},
)
class Model:
    @modal.enter()
    def load_model(self):
        from qwen_tts import Qwen3TTSModel
        import torch

        self.model = Qwen3TTSModel.from_pretrained(
            MODEL_NAME, cache_dir=CACHE_DIR, device_map="cuda", dtype=torch.bfloat16
        )

    def generate(self, tts_request: TTSRequest):
        import numpy as np
        import torch
        import gc

        INITIAL_BATCH_SIZE = 16

        for item in tts_request.synthesize:
            if not os.path.exists(f"/app/voices/{item.voice}.wav") or not os.path.exists(f"/app/voices/{item.voice}.txt"):
                raise FileNotFoundError(f"Reference audio or text for voice '{item.voice}' not found.")

        grouped = {}
        for i, item in enumerate(tts_request.synthesize):
            if item.voice not in grouped:
                grouped[item.voice] = []
            grouped[item.voice].append(i)

        results = [None] * len(tts_request.synthesize)
        sample_rate = None

        for voice, indices in grouped.items():
            ref_audio = f"/app/voices/{voice}.wav"
            ref_text = open(f"/app/voices/{voice}.txt", "r").read().strip()

            prompt_items = self.model.create_voice_clone_prompt(
                ref_audio=ref_audio,
                ref_text=ref_text,
                x_vector_only_mode=False,
            )

            current_batch_size = INITIAL_BATCH_SIZE
            current_idx = 0

            while current_idx < len(indices):
                batch_indices = indices[current_idx : current_idx + current_batch_size]
                batch_texts = [tts_request.synthesize[idx].text for idx in batch_indices]

                try:
                    wavs, sr = self.model.generate_voice_clone(
                        text=batch_texts,
                        voice_clone_prompt=prompt_items,
                    )

                    sample_rate = sr
                    for j, idx in enumerate(batch_indices):
                        results[idx] = wavs[j]
                    
                    current_idx += len(batch_indices)

                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    gc.collect()

                    if current_batch_size > 1:
                        current_batch_size = max(1, current_batch_size // 2)
                        print(f"⚠️ CUDA OOM detected. Halving batch size to {current_batch_size} and retrying...")
                    else:
                        raise RuntimeError(
                            f"CUDA OOM on a single item (batch size 1). "
                            f"The text length ({len(batch_texts)} chars) is likely too large for the GPU."
                        ) from e

        final_audio = np.concatenate(results)
        return final_audio, sample_rate
    
    @modal.method()
    def synthesize(self, tts_request: TTSRequest):
        audio, sample_rate = self.generate(tts_request)
        return audio, sample_rate
    
    @modal.fastapi_endpoint(docs=True, method="POST")
    def synthesize_api(self, request: TTSRequest, x_api_key: str = Header(None)):
        import io
        import soundfile as sf
        
        api_key = os.getenv("API_KEY")
        if x_api_key != api_key:
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        
        print(f"Received request to synthesize {len(request.synthesize)} items.")
        audio, sample_rate = self.generate(request)

        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format='WAV')
        buffer.seek(0)

        return Response(
            content=buffer.read(), 
            media_type="audio/wav"
        )
    
@app.local_entrypoint()
def main():
    import soundfile as sf

    audio, sr = Model().synthesize.remote(TTSRequest(synthesize=[
        SynthesizeRequest(text="Olá, tudo bem?", voice="Priest"),
        SynthesizeRequest(text="Isso é um teste de síntese de voz.", voice="Priest"),
        SynthesizeRequest(text="Essa é uma voz diferente.", voice="Felippe"),
    ]))

    sf.write("output.wav", audio, sr)





