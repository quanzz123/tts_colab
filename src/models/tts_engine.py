"""TTS engine interface and F5-TTS Vietnamese voice cloning loader."""

from pathlib import Path

import torch
from f5_tts.api import F5TTS
from huggingface_hub import hf_hub_download


def resolve_output_path(output_path: Path) -> Path:
    """Return a non-colliding path by appending _1, _2, ... if file exists."""
    if not output_path.exists():
        return output_path

    counter = 1
    while True:
        candidate = output_path.with_stem(f"{output_path.stem}_{counter}")
        if not candidate.exists():
            return candidate
        counter += 1


class F5VoiceCloneEngine:
    """Zero-shot Vietnamese voice cloning engine backed by F5-TTS."""

    def __init__(
        self,
        repo_id: str = "hynt/F5-TTS-Vietnamese-ViVoice",
        model_type: str = "F5TTS_Base",
        vocoder_name: str = "vocos",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Preparing {repo_id} on {self.device}...")

        ckpt_path = hf_hub_download(repo_id=repo_id, filename="model_last.pt")
        vocab_path = hf_hub_download(repo_id=repo_id, filename="vocab.txt")

        self.tts = F5TTS(
            model=model_type,
            ckpt_file=ckpt_path,
            vocab_file=vocab_path,
            vocoder_name=vocoder_name,
            device=self.device,
        )

    def synthesize(
        self,
        ref_audio: Path,
        ref_text: str,
        gen_text: str,
        output_path: Path,
        speed: float = 1.0,
    ) -> Path:
        """Clone voice from ref_audio/ref_text and synthesize gen_text."""
        target_path = resolve_output_path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        self.tts.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text=gen_text,
            file_wave=str(target_path),
            speed=speed,
        )
        print(f"Saved cloned audio to {target_path}")
        return target_path
