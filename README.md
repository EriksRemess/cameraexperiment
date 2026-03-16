# Camera Experiment

GTK4 desktop camera preview with live background effects:

- `Blur`
- `Green`
- `Transparent`
- `Image background`

It uses ONNX Runtime with CUDA when available and falls back to CPU if needed.

## License

The source code in this repository is licensed under MIT. See [LICENSE](/home/eriks/Development/cameraexperiment/LICENSE).

Third-party model files are not covered by the MIT license. They keep their own upstream licenses.

## Run

```bash
cargo run --bin cameraexperiment
```

## Install

```bash
make install
```

Default install prefix is `~/.local`.

Installed files go to:

- `~/.local/bin/cameraexperiment`
- `~/.local/share/applications/lv.apps.CameraExperiment.desktop`
- `~/.local/share/icons/hicolor/256x256/apps/cameraexperiment.png`
- `~/.local/share/cameraexperiment/models/rvm_mobilenetv3_fp32.onnx`

If you are running from the source tree, place the model files at:

- `models/rvm_mobilenetv3_fp32.onnx`

For `Image background` mode, put your image at:

- `~/Pictures/CameraExperiment/background.png`

If that file does not exist, the app uses a plain gray background for `Image` mode.

## Assets

- Models:
  - [models/rvm_mobilenetv3_fp32.onnx](/home/eriks/Development/cameraexperiment/models/rvm_mobilenetv3_fp32.onnx)

The app resolves the model asset either from the project tree or from the installed `share/cameraexperiment` directory.

Model upstream links:

- RVM project: https://github.com/PeterL1n/RobustVideoMatting
- RVM ONNX download (`rvm_mobilenetv3_fp32.onnx`): https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx

## Model license note

This project uses third-party matting models.

- `rvm_mobilenetv3_fp32.onnx` comes from RobustVideoMatting. Upstream is GPL-3.0, so redistribution has license implications.

Check the upstream model licenses before distributing this app or its packaged assets.
