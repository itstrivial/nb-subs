# nb-subs

Local Norwegian Bokmal subtitles for audio and video files, including speech
with dialects and accents.

`nb-subs` takes one media file, runs Norwegian speech recognition locally, aligns
word timings, and writes an SRT file next to the input:

```powershell
nb-subs "lecture.mp4"
# writes lecture.no.srt
```

Audio/video stays on your machine. The first run downloads model weights; later
runs reuse the local cache.

Accuracy varies with audio quality, speakers, background noise, and dialect, but
even imperfect subtitles can make Norwegian speech much easier to follow for
non-native speakers, people with impaired hearing, and anyone dealing with poor
sound.

Do not treat the generated SRT as authoritative. Names, technical terms, quotes,
and important details should be checked against the original audio/video or other
source material.

## Project Status

This is a small, best-effort project. It may not be actively maintained, and
there is no guarantee that bugs, dependency breakage, or platform-specific
issues will be fixed.

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.5 or newer.
- Python 3.12. The install commands below ask uv to fetch it if needed.
- Internet access on first run for model downloads.
- Disk space:
  - GPU install plus model cache: plan for about 13 GB.
  - CPU install is smaller, but the model cache is still about 10 GB.

Windows users can install uv with:

```powershell
winget install astral-sh.uv
```

Restart the terminal after installing uv if `uv` is not found.

## Install

### NVIDIA GPU, Windows or Linux

Use this on machines with a working NVIDIA driver:

```powershell
uv tool install --python 3.12 --torch-backend cu128 git+https://github.com/itstrivial/nb-subs.git
```

`--torch-backend cu128` makes uv install PyTorch CUDA 12.8 wheels. You do not
need to install the CUDA toolkit separately, but you do need a compatible NVIDIA
driver.

### CPU-only

Use this on machines without NVIDIA CUDA, including macOS:

```powershell
uv tool install --python 3.12 --torch-backend cpu git+https://github.com/itstrivial/nb-subs.git
```

`--torch-backend cpu` makes uv install CPU-only PyTorch wheels. CPU mode works,
but is much slower.

## Use

```powershell
nb-subs "path\to\video.mp4"
```

The output is named `<input-stem>.no.srt`. For `lecture.mp4`, that is
`lecture.no.srt`.

Supported inputs:

```text
.mp3 .mp4 .mkv .webm .wav .m4a .opus .ogg .flac
```

Options:

```text
--out DIR                 Write the SRT to another directory
--device auto|cpu|cuda    Override device detection
--force                   Overwrite an existing SRT
--doctor                  Print environment diagnostics
--debug                   Show dependency warnings normally hidden
--clean                   Delete cached model weights and exit
-y, --yes                 Skip confirmation prompts, mainly for --clean
--version                 Print the version
```

Examples:

```powershell
nb-subs lecture.mp4 --force
nb-subs lecture.mp4 --out subtitles
nb-subs lecture.mp4 --device cpu
nb-subs --doctor
```

## First Run

The first transcription downloads two models into:

```text
~/.cache/nb-subs/models/
```

Approximate sizes:

- `NbAiLab/nb-whisper-large`: 6 GB
- `NbAiLab/nb-wav2vec2-1b-bokmaal-v2`: 3.6 GB

After that, runs start from the local cache. Model loading still takes some time
on every invocation, especially on CPU.

To delete the model cache:

```powershell
nb-subs --clean
```

For scripts or CI:

```powershell
nb-subs --clean --yes
```

## Subtitles

The SRT file uses CRLF line endings and UTF-8 text. Most players auto-load
`<stem>.no.srt` when it sits next to the media file. If not, add it manually:

```powershell
mpv lecture.mp4 --sub-file=lecture.no.srt
```

In VLC, use `Subtitle -> Add Subtitle File`.

## Troubleshooting

Start with:

```powershell
nb-subs --doctor
```

Paste that output into bug reports.

### `nb-subs` hangs at startup, then Ctrl+C prints `Could not import runpy module`

This usually means PowerShell is running a broken global uv tool executable, not
the working local development environment.

Check which executable wins:

```powershell
Get-Command nb-subs -All | Format-Table CommandType,Source
```

If the first match is under `C:\Users\<you>\.local\bin\nb-subs.exe`, rebuild the
uv tool environment:

```powershell
uv tool install --force --reinstall --python 3.12 --torch-backend cu128 git+https://github.com/itstrivial/nb-subs.git
```

For CPU-only installs, replace `--torch-backend cu128` with
`--torch-backend cpu`.

If reinstalling still fails:

```powershell
uv tool uninstall nb-subs
uv tool install --python 3.12 --torch-backend cu128 git+https://github.com/itstrivial/nb-subs.git
```

### `--device cuda` says CUDA is not available

Check the NVIDIA driver first. Then check the install:

```powershell
nb-subs --doctor
```

If the tool was installed without CUDA wheels, reinstall with:

```powershell
uv tool install --force --reinstall --python 3.12 --torch-backend cu128 git+https://github.com/itstrivial/nb-subs.git
```

### FFmpeg or torchcodec warnings on Windows

`nb-subs` uses a bundled FFmpeg binary for decoding input files. Some transitive
dependencies may still warn about system FFmpeg or torchcodec. The warning is
usually harmless and hidden by default.

To install system FFmpeg anyway:

```powershell
winget install Gyan.FFmpeg
```

Restart the terminal afterwards.

### Ctrl+C is slow during model loading

The heavy model loaders run inside native extensions. Python receives Ctrl+C,
but the interrupt may not be handled until control returns to Python. This can
take a few seconds.

## Upgrade

```powershell
uv tool upgrade nb-subs
```

If dependency resolution or startup is broken, use a full reinstall instead:

```powershell
uv tool install --force --reinstall --python 3.12 --torch-backend cu128 git+https://github.com/itstrivial/nb-subs.git
```

## Uninstall

Remove cached model weights first if you want the disk space back:

```powershell
nb-subs --clean --yes
uv tool uninstall nb-subs
```

`uv tool uninstall` removes the command environment, not the downloaded model
cache.

## Advanced: Pre-Place Model Weights

If the first-run download is blocked by a firewall or policy, you can place the
model files manually with the Hugging Face CLI:

```powershell
hf download NbAiLab/nb-whisper-large `
  --include "ct2/*" "tokenizer.json" "preprocessor_config.json" `
  --local-dir ~/.cache/nb-subs/models/nb-whisper-large/

hf download NbAiLab/nb-wav2vec2-1b-bokmaal-v2 `
  --include "config.json" "model.safetensors" "preprocessor_config.json" `
            "vocab.json" "tokenizer_config.json" "special_tokens_map.json" `
            "added_tokens.json" "alphabet.json" `
  --local-dir ~/.cache/nb-subs/models/nb-wav2vec2-1b-bokmaal-v2/
```

Then copy the ASR config files into `ct2/`:

```powershell
Copy-Item ~/.cache/nb-subs/models/nb-whisper-large/tokenizer.json ~/.cache/nb-subs/models/nb-whisper-large/ct2/
Copy-Item ~/.cache/nb-subs/models/nb-whisper-large/preprocessor_config.json ~/.cache/nb-subs/models/nb-whisper-large/ct2/
New-Item -ItemType File ~/.cache/nb-subs/models/nb-whisper-large/ready
New-Item -ItemType File ~/.cache/nb-subs/models/nb-wav2vec2-1b-bokmaal-v2/ready
```

Skipping `pytorch_model.bin` and `language_model/` is intentional. The aligner
uses `model.safetensors`; the KenLM language model is not needed.

## Development

Run the pure chunker tests:

```powershell
uv run python -m unittest discover tests -v
```

## License

MIT. See [LICENSE](LICENSE).

Models:

- [`NbAiLab/nb-whisper-large`](https://huggingface.co/NbAiLab/nb-whisper-large)
- [`NbAiLab/nb-wav2vec2-1b-bokmaal-v2`](https://huggingface.co/NbAiLab/nb-wav2vec2-1b-bokmaal-v2)

Both model repositories are Apache 2.0 licensed.
