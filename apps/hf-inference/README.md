# Hugging Face inference application

```text
src/
  inference/   # Model loading, text generation, image classification
  serve/       # HTTP routes, configuration, native server entry point
public/        # Browser HTML, CSS, JavaScript
tests/         # Inference/HTTP tests and reference fixtures
audit/         # Parity tooling, Python oracle scripts, reports
onnx/          # Bounded static graph-import experiment, tests and reports
```

The dependency direction is `serve → inference → @affon/huggingface`.
Inference has no dependency on serving or browser code.

Generated model data lives under `artifacts/`:

```text
artifacts/
  hf-cache/    # downloaded native Hugging Face snapshots
  vit/         # prepared ViT source/reference files
  vit-onnx/    # converted ViT graph
  mobilenet/   # MobileNet source plus converted graph
  ast/         # AST source plus converted graph
  whisper/     # Whisper source, graphs, and decoder data
```

Only the directory skeleton is tracked. Generated contents are ignored by Git.
The server automatically discovers complete optional bundles in these standard
locations; explicit `AFFON_*_DIR` variables can still override them.

Run from the repository root:

```sh
AFFON_DEVICE=metal AFFON_HF_CACHE="$PWD/apps/hf-inference/artifacts/hf-cache" \
  ./build/affon apps/hf-inference/src/serve/server.ts
```

- [Serving and browser UI](src/serve/README.md)
- [Core inference](src/inference/README.md)
- [Audits and reference generation](audit/README.md)
- Historical performance experiments are in the [daydream archive](https://github.com/neucine/daydream/tree/main/projects/affon/archives/2026-12-04/parity-history/benchmark/hf-inference).
- [ONNX graph-import experiment](onnx/README.md)

```sh
./build/affon test apps/hf-inference/tests
./build/affon apps/hf-inference/tests/serve/image-url-check.ts
```

### Image model choices

The playground always loads **ViT native**. Enable **ViT ONNX** and
**MobileNet ONNX** with optional local artifact paths:

```sh
AFFON_DEVICE=metal \
AFFON_VIT_ONNX_DIR=/models/vit-graph \
AFFON_MOBILENET_DIR=/models/mobilenet-hf \
AFFON_MOBILENET_ONNX_DIR=/models/mobilenet-graph \
affon apps/hf-inference/src/serve/server.ts
```

Keep the existing HF cache/offline settings as needed. Graph directories contain
`graph.json` and `weights.safetensors` produced by the [ONNX conversion flow](onnx/README.md).
The MobileNet HF directory contains the matching `config.json` and
`preprocessor_config.json`. Both MobileNet paths must be supplied together.
Unconfigured models are omitted from the selector; invalid configured artifacts
fail startup. All configured models are loaded once and reused.

Both uploads and downloaded image URLs use the selected model. Results show its
HF ID, native-adapter/ONNX-graph execution path, compute device, model inference
time (including output readback), and total RGB preprocessing/classification time.
Download and browser image decoding are outside that total. The HTTP API accepts
`model=vit-native|vit-onnx|mobilenet-onnx`; omitted model defaults to ViT native,
and unknown/unavailable models return 400.

MobileNet uses native shortest-edge resize to 256 followed by a 224 center crop;
ViT resizes directly to 224 square. MobileNet's 1001 output labels include the
checkpoint's background class. No Python is needed while serving or preprocessing.

### Audio classification

The **Audio classification** tab runs AST's 35 English speech-command labels.
Upload a short WAV, preview it locally, then choose **Classify audio**. The server
decodes, downmixes, resamples and computes spectrogram features in Affon. It
accepts mono/stereo PCM8/16/24/32 or float32 WAV, 8–96 kHz, 25 ms–30 s, at most
16 MiB. It classifies the first 1.295 seconds and reports truncation. Other codecs
and extensible WAV are not supported yet. Say a single word near the start;
there is no speech/silence rejection or transcription.

Prepare the pinned model once (Python is only preparation/reference tooling):

```sh
python apps/hf-inference/onnx/export-audio-model.py \
  --revision 315b0b847a3ca207e68b718503ad72066612eacd \
  --output apps/hf-inference/artifacts/ast \
  --wav apps/hf-inference/tests/fixtures/command-yes.wav
python packages/@affon/onnx/tools/convert.py \
  apps/hf-inference/artifacts/ast/model.onnx apps/hf-inference/artifacts/ast
AFFON_DEVICE=metal AFFON_AST_ONNX_DIR=apps/hf-inference/artifacts/ast \
  affon apps/hf-inference/onnx/check-audio.ts
```

Add `AFFON_AST_DIR=apps/hf-inference/artifacts/ast/source` and
`AFFON_AST_ONNX_DIR=apps/hf-inference/artifacts/ast` to the existing server launch environment.
The model is optional, and both paths must be supplied together. Without them,
the audio tab explains that it is unavailable. `POST /api/classify-audio` accepts
raw `audio/wav` bytes and returns top predictions, source audio metadata,
truncation status, device, and inference/total timing.

### Speech to text (Whisper)

The **Speech to text** tab runs `openai/whisper-tiny.en` using a native frontend
and cached ONNX decoding. Upload an English WAV up to 30 seconds and 16 MiB.
The model context supports 254 generated tokens, but the interactive app caps
each request at 32 so a missed end token cannot occupy the server indefinitely.
The UI marks transcripts that reach that limit. No timestamps, long-form
segmentation or silence detection yet.

Prepare the pinned graphs and independent reference once:

```sh
python apps/hf-inference/onnx/export-whisper.py \
  --revision 87c7102498dcde7456f24cfd30239ca606ed9063 \
  --output apps/hf-inference/artifacts/whisper \
  --wav apps/hf-inference/tests/fixtures/whisper-sentence.wav
python apps/hf-inference/onnx/export-whisper-cache.py apps/hf-inference/artifacts/whisper
for part in encoder decoder cross step; do
  python packages/@affon/onnx/tools/convert.py \
    apps/hf-inference/artifacts/whisper/$part/model.onnx apps/hf-inference/artifacts/whisper/$part
done
AFFON_DEVICE=metal AFFON_WHISPER_DIR=apps/hf-inference/artifacts/whisper \
  affon apps/hf-inference/onnx/check-whisper.ts
```

Add `AFFON_WHISPER_DIR=apps/hf-inference/artifacts/whisper` to the existing server environment.
This bundle includes source configuration/tokenizer, embeddings/positions,
generation settings and converted encoder/cross/step directories. The full-prefix
`decoder` and reference tensors are audit artifacts, not required for serving.
The optional model loads once; each transcription owns its decoder caches.
`POST /api/transcribe` takes `audio/wav` bytes and returns text, token IDs,
encoder/inference/total timings and truncation status. The UI is kept in
`public/transcription.js`, separate from inference and serving code.

### SmolLM2 instruction generation

Set `AFFON_SMOLLM2=135M`, `360M`, `1.7B`, or `all` with a freshly built runtime
(`1` remains an alias for `135M`). The Text generation tab adds the selected
instruction model or models alongside DistilGPT-2. `all` exposes every pinned
SmolLM2 size. Set `AFFON_TEXT_ONLY=1` to omit DistilGPT-2 and image/audio models;
the 135M model remains the default when all sizes are loaded.
Pinned BF16 checkpoints retain BF16 parameter storage and cast within the current
f32 model graph. CPU, Metal, and CUDA
are selectable; each backend needs validation on its own host.
See [serving](src/serve/README.md#smollm2-instructions) for launch/API usage and
[audits](audit/README.md#smollm2) for reference validation.
