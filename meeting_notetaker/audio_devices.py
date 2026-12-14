"""Windows WASAPI audio device discovery helpers (loopback + microphone)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    sample_rate: int
    channels: int
    is_loopback: bool
    is_default: bool = False


def _find_default_loopback_index(pa: Any) -> int | None:
    try:
        default_lb = pa.get_default_wasapi_loopback()
        if default_lb is not None:
            return int(default_lb["index"])
    except Exception:
        pass

    try:
        wasapi_info = pa.get_host_api_info_by_type(
            __import__("pyaudiowpatch").paWASAPI
        )
        default_out = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        out_name = default_out["name"]
        for lb in pa.get_loopback_device_info_generator():
            if out_name in lb["name"]:
                return int(lb["index"])
    except Exception:
        pass

    return None


def _find_default_mic_index(pa: Any) -> int | None:
    try:
        import pyaudiowpatch as pyaudio

        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        idx = int(wasapi_info["defaultInputDevice"])
        if idx >= 0:
            info = pa.get_device_info_by_index(idx)
            if not info.get("isLoopbackDevice", False) and info["maxInputChannels"] > 0:
                return idx
    except Exception:
        pass

    try:
        info = pa.get_default_input_device_info()
        if not info.get("isLoopbackDevice", False) and info["maxInputChannels"] > 0:
            return int(info["index"])
    except Exception:
        pass

    return None


def list_audio_devices() -> tuple[list[AudioDevice], list[AudioDevice]]:
    """Return (loopback_devices, microphone_devices) available on this PC."""
    import pyaudiowpatch as pyaudio

    loopbacks: list[AudioDevice] = []
    mics: list[AudioDevice] = []

    with pyaudio.PyAudio() as pa:
        default_lb = _find_default_loopback_index(pa)
        default_mic = _find_default_mic_index(pa)

        try:
            wasapi_api_idx = pa.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
        except Exception:
            wasapi_api_idx = None

        for lb in pa.get_loopback_device_info_generator():
            idx = int(lb["index"])
            loopbacks.append(
                AudioDevice(
                    index=idx,
                    name=str(lb["name"]),
                    sample_rate=int(lb["defaultSampleRate"]),
                    channels=int(lb["maxInputChannels"]),
                    is_loopback=True,
                    is_default=(idx == default_lb),
                )
            )

        for idx in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(idx)
            if info.get("isLoopbackDevice", False):
                continue
            if int(info["maxInputChannels"]) <= 0:
                continue
            # Prefer WASAPI inputs to avoid duplicate MME/DirectSound/WDM-KS entries
            if wasapi_api_idx is not None and info["hostApi"] != wasapi_api_idx:
                continue
            mics.append(
                AudioDevice(
                    index=idx,
                    name=str(info["name"]),
                    sample_rate=int(info["defaultSampleRate"]),
                    channels=int(info["maxInputChannels"]),
                    is_loopback=False,
                    is_default=(idx == default_mic),
                )
            )

    return loopbacks, mics


def resolve_capture_devices(
    pa: Any,
    loopback_index: int | None = None,
    mic_index: int | None = None,
    capture_mic: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve the loopback device dict and optional microphone device dict."""
    if loopback_index is not None:
        lb_info = pa.get_device_info_by_index(loopback_index)
        if not lb_info.get("isLoopbackDevice", False):
            raise ValueError(
                f"Device index {loopback_index} ({lb_info['name']}) is not a WASAPI loopback device."
            )
    else:
        default_lb = _find_default_loopback_index(pa)
        if default_lb is None:
            raise RuntimeError(
                "No Windows WASAPI loopback device found. Make sure an output speaker/headset is connected."
            )
        lb_info = pa.get_device_info_by_index(default_lb)

    mic_info: dict[str, Any] | None = None
    if capture_mic:
        if mic_index is not None:
            mic_info = pa.get_device_info_by_index(mic_index)
            if int(mic_info["maxInputChannels"]) <= 0:
                raise ValueError(
                    f"Device index {mic_index} ({mic_info['name']}) has no input channels."
                )
        else:
            default_mic = _find_default_mic_index(pa)
            if default_mic is not None:
                mic_info = pa.get_device_info_by_index(default_mic)

    return lb_info, mic_info
