"""Zero-shot Vietnamese voice cloning CLI using F5-TTS."""

import argparse
from pathlib import Path

from src.models.tts_engine import F5VoiceCloneEngine

DEFAULT_REF_TEXT = (
    "Một cơn bão cát đã xảy ra, đã thấy một cơn gió lạnh giá, "
    "trời dọa mưa, xe cộ bị hỏng."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone voice with F5-TTS Vietnamese.")
    parser.add_argument(
        "--ref-audio",
        type=Path,
        default=Path("audio.wav"),
        help="Path to reference voice WAV file.",
    )
    parser.add_argument(
        "--ref-text",
        type=str,
        default=DEFAULT_REF_TEXT,
        help="Exact transcript of the reference audio.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Xin chào, đây là giọng nói được nhân bản bằng trí tuệ nhân tạo trên Google Colab.",
        help="Target text to synthesize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cloned.wav"),
        help="Output WAV file path.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to run inference on (defaults to cuda if available).",
    )
    args = parser.parse_args()

    engine = F5VoiceCloneEngine(device=args.device)
    engine.synthesize(
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        gen_text=args.text,
        output_path=args.output,
        speed=args.speed,
    )


if __name__ == "__main__":
    main()
