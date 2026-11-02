from pathlib import Path
from comet import load_from_checkpoint
from huggingface_hub import snapshot_download

def load_comet_model(model_id="Unbabel/wmt23-cometkiwi-da-xl"):
    model_dir = snapshot_download(
        repo_id=model_id,
        token=True,
        allow_patterns=["hparams.yaml", "checkpoints/model.ckpt"],
    )
    model = load_from_checkpoint(
        str(Path(model_dir) / "checkpoints/model.ckpt")
    )
    model.eval()
    return model.to("cuda")  


def score_translation(model, source_texts, translations, batch_size=16, gpus=1):
    if len(source_texts) != len(translations):
        raise ValueError("Input lists must have equal lengths")
    if not source_texts:
        return []
    
    data = [
        {
            "src": source,
            "mt": translation
        }
        for source, translation in zip(source_texts, translations)
    ]

    prediction = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus
    )
    return [float(score) for score in prediction.scores]