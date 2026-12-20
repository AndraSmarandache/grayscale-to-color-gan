# Colorization Explorer

Explore grayscale-to-color predictions, LAB channels, U-Net feature maps, and uncertainty. See the [demo screenshots](../README.md#web-demo) for examples.

## Checkpoints

Both interfaces need a trained generator checkpoint. Train or export a generator using the [experiment notebooks](../notebooks/), then place the `.pt` or `.pth` file in `models/` at the repository root.

Use a filename such as `pretrained_generator.pth` for the base generator. Include `uncertainty` in the filename if the model has an uncertainty head, for example `uncertainty_epoch_20.pth`.

## Streamlit

From the repository root, in a Python virtual environment:

```bash
python -m pip install -r web/requirements.txt
python -m streamlit run web/streamlit_app.py
```

Select your checkpoint in the sidebar and upload a photo. To look for checkpoints in another directory, set the `MODELS_DIR` environment variable to that directory before launching Streamlit.

## FastAPI

From the repository root, using the same dependencies:

```bash
python -m uvicorn web.app:app --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Set `CHECKPOINT_PATH` before launch to choose a specific checkpoint file as the initial model.
