"""Offline Windows benchmark. Run with python -m benchmarks.offline_transcription."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from meeting_notetaker.config import DEFAULT_CONFIG
from meeting_notetaker.gemini_client import archive_session_wavs
from meeting_notetaker.transcriber import (
    _decode_audio_16k,
    _load_whisper_model,
    _transcribe_archive,
    _transcribe_single_track,
)

# Each row contains spoken fragments, reference terms, and numeric fields.
CASES = [
    (["Check the torque on the flange bolts at eighty five newton meters."],
     ["torque", "flange", "bolts", "newton meters"], ["85"]),
    (["The pressure drop is two point seven five bar across the isolation valve."],
     ["pressure drop", "bar", "isolation valve"], ["2.75"]),
    (["Send the R F I for drawing P zero four two, revision B."],
     ["RFI", "drawing", "revision B"], ["P042"]),
    (["The project baseline moved by thirteen days, not thirty."],
     ["baseline"], ["13", "30"]),
    (["The critical path includes procurement and commissioning for phase six."],
     ["critical path", "procurement", "commissioning"], ["6"]),
    (["Open a change request for twelve point five percent contingency."],
     ["change request", "contingency"], ["12.5%"]),
    (["Inspect the weld and verify the tolerance of zero point zero five millimeters."],
     ["weld", "tolerance", "millimeters"], ["0.05"]),
    (["Assign the risk register to quality assurance by September eighteenth."],
     ["risk register", "quality assurance"], ["18"]),
    (["The lead time for the circuit breaker is fourteen weeks."],
     ["lead time", "circuit breaker"], ["14"]),
    (["Record the voltage at two hundred and thirty volts and the current at fifteen amps."],
     ["voltage", "volts", "current", "amps"], ["230", "15"]),
    (["Close the punch list before the handover on level twenty four."],
     ["punch list", "handover"], ["24"]),
    (["Confirm the purchase order for pump A zero seven at sixty hertz."],
     ["purchase order", "pump", "hertz"], ["A07", "60"]),
    (["إحنا لازم نراجع", "the project schedule", "قبل الخميس"],
     ["project schedule"], []),
    (["هنبعت", "the change order", "بكرة الساعة تلاتة"],
     ["change order"], ["3"]),
    (["The safety factor is", "اتنين ونص", "for the support bracket."],
     ["safety factor", "support bracket"], ["2.5"]),
    (["محتاجين نراجع", "the load test at fifty kilonewtons", "قبل التسليم"],
     ["load test", "kilonewtons"], ["50"]),
]


def is_arabic(text):
    return bool(re.search("[ء-ي]", text))


def synthesize(folder, voices):
    requests = []
    clips = []
    for voice in voices:
        for fragments, terms, numbers in CASES:
            paths = []
            for fragment in fragments:
                name = f"part{len(requests)}.wav"
                speaker = "Hoda" if is_arabic(fragment) else voice
                requests.append({"voice": "Microsoft " + speaker, "text": fragment, "name": name})
                paths.append(folder / name)
            clips.append((voice, fragments, terms, numbers, paths))
    (folder / "speech.json").write_text(json.dumps(requests), encoding="utf-8")
    script = """
# Render locally installed Windows voices to WAV without playing any sound.
$Folder = $env:NOTETAKER_BENCH_DIR
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$synth = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]::new()
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq ('IAsyncOperation' + [char]96 + '1') } |
    Select-Object -First 1
$render = $asTask.MakeGenericMethod($streamType)
$requests = Get-Content -LiteralPath (Join-Path $Folder 'speech.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($request in $requests) {
    $voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object DisplayName -eq $request.voice | Select-Object -First 1
    if (!$voice) { throw "Missing Windows voice $($request.voice)" }
    $synth.Voice = $voice
    $operation = $synth.SynthesizeTextToStreamAsync($request.text)
    $stream = $render.Invoke($null, @($operation)).GetAwaiter().GetResult()
    $audio = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
    $file = [System.IO.File]::Create((Join-Path $Folder $request.name))
    try { $audio.CopyTo($file) }
    finally {
        $file.Dispose()
        $audio.Dispose()
        $stream.Dispose()
    }
}
$synth.Dispose()
"""
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, "NOTETAKER_BENCH_DIR": str(folder)},
        check=True,
    )
    for i, (voice, fragments, terms, numbers, paths) in enumerate(clips):
        samples = np.concatenate([_decode_audio_16k(path) for path in paths])
        clip = folder / f"sample{i}.wav"
        with wave.open(str(clip), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        yield voice, fragments, terms, numbers, clip


def score(text, targets):
    """Exact field recall, ignoring case and common formatting variants."""
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", text.casefold())
    text = re.sub(r"\b([ap])[\s.-]+(0\d+)\b", r"\1\2", text)
    text = re.sub(r"\s*percent\b", "%", text)
    text = re.sub(r"\bkilo[- ]newtons\b", "kilonewtons", text)
    text = re.sub(r"\bproject's\b", "project", text)
    return sum(bool(re.search(r"(?<![\w.])" + re.escape(field.casefold()) + r"(?!\w|\.\d)", text))
               for field in targets)


def evaluate(totals, label, turns, cases):
    text = " ".join(turn.text for turn in turns)
    for category, fields in (
        ("terms", [term for _, _, terms, _, _ in cases for term in terms]),
        ("numbers", [value for _, _, _, numbers, _ in cases for value in numbers]),
        ("Arabic", [part for _, parts, _, _, _ in cases for part in parts if is_arabic(part)]),
    ):
        if fields:
            totals[label, category, "hits"] += score(text, fields)
            totals[label, category, "count"] += len(fields)
    print(label, cases[0][-1].stem, ascii(text), flush=True)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    name = "distil-small.en"
    for required in ("model.bin", "tokenizer.json"):
        if not (DEFAULT_CONFIG.models_dir / name / required).is_file():
            raise FileNotFoundError(f"Missing local {name}/{required}")
    model, device = _load_whisper_model(name, models_dir=DEFAULT_CONFIG.models_dir)
    print(name, device, flush=True)
    totals = Counter()
    with tempfile.TemporaryDirectory(dir=DEFAULT_CONFIG.root_dir) as tmp:
        folder = Path(tmp)
        samples = list(synthesize(folder, ["David", "Zira"]))
        for sample in samples:
            label = "mixed" if any(is_arabic(part) for part in sample[1]) else "English"
            turns = _transcribe_single_track(model, sample[-1], "Speaker", "en")
            evaluate(totals, label, turns, [sample])

        # Deliberate simultaneous speech. Both runs use the same encoded archive.
        for index in range(12):
            pair = [samples[index], samples[len(CASES) + (index + 6) % 12]]
            meta = {"session_id": f"pair{index}"}
            for key, sample in zip(("others_wav", "you_wav"), pair):
                track = folder / f"{key}.wav"
                shutil.copyfile(sample[-1], track)
                meta[key] = str(track)
            path = folder / "pair_meta.json"
            path.write_text(json.dumps(meta), encoding="utf-8")
            archive = archive_session_wavs(path)
            if archive is None:
                raise RuntimeError("Benchmark archive could not be encoded")
            mono = _transcribe_single_track(model, archive, "Speaker", "en")
            separate = _transcribe_archive(model, archive, "en")
            evaluate(totals, "mono", mono, pair)
            evaluate(totals, "separate", separate, pair)
    for (label, category, key), count in totals.items():
        if key == "count":
            print(label, category, f"{totals[label, category, 'hits']}/{count}")


if __name__ == "__main__":
    main()
