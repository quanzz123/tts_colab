"""Quick TTS inference script using Hugging Face VITS (MMS-TTS)."""

import argparse
from pathlib import Path

import scipy.io.wavfile
import torch
from transformers import AutoTokenizer, VitsModel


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


def synthesize(
    text: str,
    output_path: Path,
    model_id: str = "facebook/mms-tts-vie",
    device: str | None = None,
) -> Path:
    """Synthesize speech from text and save as a WAV file."""
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_id} on {target_device}...")

    model = VitsModel.from_pretrained(model_id).to(target_device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    inputs = tokenizer(text, return_tensors="pt").to(target_device)
    with torch.no_grad():
        waveform = model(**inputs).waveform

    audio = waveform.squeeze().cpu().numpy()
    target_path = resolve_output_path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(
        target_path,
        rate=model.config.sampling_rate,
        data=audio,
    )
    print(f"Saved audio to {target_path} (sample rate: {model.config.sampling_rate} Hz)")
    return target_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TTS inference.")
    parser.add_argument(
        "--text",
        type=str,
        default="xin chào đây là đài tiếng nói việt nam phát thành từ thủ đô nước cộng hòa xã hội chủ nghĩa việt nam",
        help="Input text to synthesize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/output.wav"),
        help="Output WAV file path.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/mms-tts-vie",
        help="Hugging Face model ID.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to run inference on (defaults to cuda if available).",
    )
    args = parser.parse_args()
    synthesize(
        text=args.text,
        output_path=args.output,
        model_id=args.model,
        device=args.device,
    )


if __name__ == "__main__":
    main()
