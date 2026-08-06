import argparse
import os

# Suppress OpenBLAS NUM_THREADS warnings on machines with >24 logical cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import sys
from pathlib import Path
from threading import Thread


def custom_except_hook(gr, exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, gr.Error):
        print(f"Gradio-handled Error: {exc_value}")
    else:
        import traceback

        print("--- Uncaught Exception ---")
        traceback.print_exception(exc_type, exc_value, exc_traceback)
        print("--------------------------")


def _get_pytorch_version_tuple(version_str):
    """Convert version string like '2.9.0' to tuple (2, 9, 0) for comparison."""
    parts = version_str.split("+")[0].split("-")[0].split(".")
    return tuple(int(part) for part in parts[:3])


def main():
    parser = argparse.ArgumentParser(description="MangaTranslator")
    parser.add_argument(
        "--models",
        type=str,
        default="./models",
        help="Directory containing YOLO model files",
    )
    parser.add_argument(
        "--fonts",
        type=str,
        default="./fonts",
        help="Base directory containing font pack subdirectories",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open in the default web browser",
    )
    parser.add_argument(
        "--port", type=int, default=7676, help="Port number for the web UI"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Force CPU usage even if CUDA is available"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio Live URL (https://<hash>.gradio.live). "
             "Required for Google Colab / remote access. The URL is created via "
             "Gradio's built-in tunnel (no separate cloudflared needed).",
    )
    parser.add_argument(
        "--drive-output",
        type=str,
        default="",
        help="If set, also mirror final output images to this Google Drive path "
             "(e.g. /content/drive/MyDrive/MangaTranslator/output). The local "
             "./output folder remains the primary write target.",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1024,
        help="Maximum size in megabytes for shareable Gradio Live transfers "
             "(default: 1024). Increase if uploading large batch outputs.",
    )
    args = parser.parse_args()

    import gradio as gr
    import torch

    from core._version import __version__
    from core.device import get_best_device
    from ui import layout
    from utils.update_checker import check_for_update

    sys.excepthook = lambda exc_type, exc_value, exc_traceback: custom_except_hook(
        gr, exc_type, exc_value, exc_traceback
    )

    # PyTorch 2.9.0+ uses PYTORCH_ALLOC_CONF, older versions use PYTORCH_CUDA_ALLOC_CONF
    _pytorch_version = _get_pytorch_version_tuple(torch.__version__)
    if _pytorch_version >= (2, 9, 0):
        # Helps prevent fragmentation OOM errors on some GPUs
        os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:512"
    else:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

    MODELS_DIR = Path(args.models)
    FONTS_BASE_DIR = Path(args.fonts)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FONTS_BASE_DIR, exist_ok=True)

    target_device = torch.device("cpu") if args.cpu else get_best_device()

    device_info_str = "CPU"
    if target_device.type == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
            device_info_str = f"CUDA ({gpu_name}, ID: 0)"
        except Exception:
            device_info_str = "CUDA (Unknown GPU Name)"
    elif target_device.type == "xpu":
        try:
            gpu_name = torch.xpu.get_device_name(0)
            device_info_str = f"XPU ({gpu_name}, ID: 0)"
        except Exception:
            device_info_str = "XPU (Unknown GPU Name)"
    elif target_device.type == "mps":
        device_info_str = "MPS (Apple Silicon)"
    print(f"Using device: {device_info_str.upper()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"MangaTranslator version: v{__version__}")

    def _update_notice():
        available, latest = check_for_update(
            __version__, repo="meangrinch/MangaTranslator", timeout=3.0
        )
        if available and latest:
            print(f"UPDATE AVAILABLE: v{latest.lstrip('v')}")

    Thread(target=_update_notice, daemon=True).start()

    # Optional Google Drive output mirror (Colab use case).
    # We import lazily so the flag is harmless on machines without gdrive.
    if args.drive_output:
        try:
            from pathlib import Path as _P
            drive_out = _P(args.drive_output)
            drive_out.mkdir(parents=True, exist_ok=True)
            print(f"Google Drive output mirror enabled: {drive_out}")
            # Expose to the pipeline via env var (read by the output writer hook
            # if present). Non-fatal if the pipeline doesn't use it.
            os.environ["MANGATRANSLATOR_DRIVE_OUTPUT"] = str(drive_out)
        except Exception as exc:
            print(f"Warning: could not enable Drive output mirror ({exc})")

    app = layout.create_layout(
        models_dir=MODELS_DIR,
        fonts_base_dir=FONTS_BASE_DIR,
        target_device=target_device,
    )

    app.queue()
    # When --share is set, Gradio creates a public https://<hash>.gradio.live
    # URL. This is the official Gradio Live tunnel — safe to expose on Colab.
    # If --share is not set, the app is only reachable on localhost (default).
    app.launch(
        inbrowser=args.open_browser,
        server_port=args.port,
        show_error=True,
        share=args.share,
        max_file_size=args.max_size if args.max_size > 0 else None,
    )


if __name__ == "__main__":
    main()
