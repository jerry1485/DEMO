# Audio-Driven Face Video Generation

A deep learning project for generating realistic talking face videos from audio input, combining **Flow Matching** (OT) and **Face Generation Control** (FGC) technologies.

![Demo](fig-1.jpg)

## Features

- 🎤 Audio-driven lip sync generation
- 🎭 Emotion control (7 basic emotions: angry, disgust, fear, happy, neutral, sad, surprise)
- 🎬 High-quality video generation with Flow Matching Transformer
- 🖼️ Support for both single image and video sequence driving

## Project Structure

```
├── generate.py              # Main inference script
├── configs/                 # Configuration files
├── models/
│   ├── demo/
│   │   ├── flow/           # Flow Matching (OT) model
│   │   │   ├── OT.py       # Main OT model
│   │   │   ├── FMT.py      # Flow Matching Transformer
│   │   │   └── ...
│   │   └── fgc/            # Face Generation Control model
│   │       └── networks/   # Network architectures
│   ├── inferencer.py       # FGC inference module
│   └── model_builder.py    # Model construction
├── options/                # Command line options
└── requirements.txt        # Dependencies
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download pretrained models and place them in `checkpoints/`:
- `float.pth` - OT model weights
- `wav2vec2-base-960h/` - Audio encoder
- `wav2vec-english-speech-emotion-recognition/` - Emotion recognition model
- FGC model weights (appearance, motion, audio, generator)

## Usage

### Basic Inference

```bash
python generate.py \
    --ref_path <path_to_reference_image> \
    --aud_path <path_to_audio_file> \
    --pose_path <path_to_pose_driving_image> \
    --exp_path <path_to_expression_driving_image> \
    --eye_path <path_to_eye_driving_image> \
    --res_video_path <output_video_path>
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ref_path` | Reference face image | Required |
| `--aud_path` | Audio file (WAV format) | Required |
| `--pose_path` | Pose driving image/folder | Required |
| `--exp_path` | Expression driving image/folder | Required |
| `--eye_path` | Eye driving image/folder | Required |
| `--emo` | Emotion control | None (auto-detect) |
| `--a_cfg_scale` | Audio guidance scale | 2.0 |
| `--nfe` | Number of function evaluations | 10 |
| `--no_crop` | Disable face cropping | False |

### Emotion Control

You can specify the emotion for generation:
```bash
python generate.py ... --emo happy
```

Available emotions: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`

## Model Architecture

### OT (Optimal Transport / Flow Matching)

The core video generation model using Flow Matching technique:
- **AudioEncoder**: Extracts audio features using Wav2Vec2
- **Audio2Emotion**: Predicts emotion from audio
- **FlowMatchingTransformer (FMT)**: Generates motion latents
- **MotionAutoencoder**: Encodes/decodes facial motion

### FGC (Face Generation Control)

Extracts control signals from driving inputs:
- **net_appearance**: Identity/appearance features
- **net_motion**: Head pose, eye, emotion features
- **net_audio**: Audio-driven mouth features
- **net_generator**: Final image synthesis

## Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.x (for GPU acceleration)

See `requirements.txt` for full dependency list.

## License

See [LICENSE.md](LICENSE.md) for details.

## Acknowledgments

- [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) for audio encoding
- Flow Matching techniques from recent research
