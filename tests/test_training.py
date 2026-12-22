"""The training script: it trains only when asked, and saves only a model that passes its checks."""
import numpy as np
import pytest
from keras import models, utils

from scripts import train_model
from smart_vacuum.config import LETTERE

CLASSES = len(train_model.CLASSI)


def tiny_dataset(per_letter=40, seed=0):
    # Each letter is a bright square in a different place: easy enough to learn in a few epochs.
    rng = np.random.default_rng(seed)
    x, y = [], []
    for k in range(len(LETTERE)):
        img = rng.uniform(0, 0.2, (per_letter, 28, 28, 1)).astype("float32")
        img[:, 4 * k:4 * k + 6, 4 * k:4 * k + 6] = 1
        x.append(img)
        y += [k] * per_letter
    x, y = np.concatenate(x), utils.to_categorical(y, CLASSES)
    return (x, y), (x, y), (x, y)


def test_saves_a_verified_model(tmp_path):
    out = tmp_path / "model.keras"
    accuracy = train_model.addestra(tiny_dataset(), epoche=5, seed=0, uscita=out,
                                    accuratezza_minima=0.9, esempi=False)
    assert accuracy >= 0.9
    reloaded = models.load_model(out, compile=False)
    assert reloaded.output_shape == (None, CLASSES)


def test_rejects_a_bad_model_and_keeps_the_old_file(tmp_path):
    out = tmp_path / "model.keras"
    out.write_bytes(b"old model")
    with pytest.raises(RuntimeError, match="accuratezza"):
        train_model.addestra(tiny_dataset(), epoche=1, seed=0, uscita=out,
                             accuratezza_minima=1.01, esempi=False)
    assert out.read_bytes() == b"old model"


def test_same_seed_same_model(tmp_path):
    predictions = []
    for name in ("a.keras", "b.keras"):
        train_model.addestra(tiny_dataset(), epoche=2, seed=7, uscita=tmp_path / name,
                             accuratezza_minima=0, esempi=False)
        model = models.load_model(tmp_path / name, compile=False)
        predictions.append(model.predict(tiny_dataset()[2][0], verbose=0))
    np.testing.assert_allclose(predictions[0], predictions[1], atol=1e-6)


def test_check_reads_the_examples_with_the_shipped_model():
    path = train_model.RADICE / "models" / "smart_vacuum.keras"
    model = models.load_model(path, compile=False)
    (x, y), _, _ = tiny_dataset(per_letter=2)
    _, problems = train_model.verifica(path, model, x, y, accuratezza_minima=0, esempi=True)
    assert problems == []


def test_emnist_images_are_transposed_back():
    # EMNIST stores every image with rows and columns swapped.
    image = np.zeros((1, 28, 28), np.uint8)
    image[0, 0, 5] = 255  # row 0, column 5 in the file
    x, _ = train_model.prepara(image, np.array([train_model.ETICHETTE_EMNIST[0]]))
    assert x[0, 5, 0, 0] == 1  # row 5, column 0 once straightened
