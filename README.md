# Checkout Assistant – Fruit and Vegetable Recognition

Group project in Statistical Programming and Machine Learning.

A camera above the checkout scale photographs a loose fruit or vegetable, and a convolutional neural network (CNN) suggests the three most likely items. The customer confirms the right one with one tap instead of searching a menu. This first study covers nine items: apple, honeydew melon, kiwi, nectarine, onion, plum, potato, Spanish pear and watermelon.

## Results in brief

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Logistic regression on color histograms (baseline) | 74.0% | 0.652 |
| CNN with dropout | 98.5% | 0.986 |

The test score is optimistic. On photography sessions the model has not seen, the CNN's macro-F1 falls from 0.928 to 0.777, and on our own photos the first suggestion was right for 5 of 14 photos. The right item was among the three suggestions for 13 of 14. The notebook explains why: the model has partly learned the backgrounds of the training photos.

## Project structure

```text
├── app.py                        Streamlit app (checkout demo)
├── best_cnn_dropout_model.pth    Final CNN, used by the app
├── best_cnn_model.pth            CNN without dropout (comparison)
├── data/
│   ├── raw_images/               image dataset, one folder per class
│   ├── own_photos/               our own test photos, one folder per class
│   ├── dataset_split.csv         shared train/validation/test split
│   └── fruit_color_rois.csv      manually selected color regions (EDA)
├── images/                       screenshots of the app
├── notebooks/
│   └── fruit_classification.ipynb  the full analysis
├── results/                      saved training histories and cross-validation results
└── src/                          shared code: preprocessing, evaluation, model, prediction
```

## Installation

Requires Python 3.12 or later.

```bash
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Git Bash): `source .venv/Scripts/activate`
- macOS / Linux: `source .venv/bin/activate`

Then install the packages:

```bash
python -m pip install -r requirements.txt
```

## Run the notebook

Open `notebooks/fruit_classification.ipynb`, select the `.venv` kernel and run all cells. The settings at the top of the notebook control the slow steps:

- `TRAIN_CNN = False` loads the saved CNN weights instead of retraining.
- `RUN_CNN_GROUPED_CV = False` loads the saved cross-validation results instead of training the CNN ten more times.

## Run the app

From the project root:

```bash
streamlit run app.py
```

The app opens in the browser at `http://localhost:8501`. Upload a photo of one of the nine items, or take one with the camera.

## Known limitations

The model performs well on photos from the original dataset, but much worse on photos from other settings. On our own photos the first suggestion was right 36% of the time, and on four product photos from a grocery website it was wrong every time, often with close to 100% confidence. The model has partly learned the backgrounds and lighting of the training photos (domain shift), and its confidence is not a reliable sign of whether it is right (overconfidence). Section 7 of the notebook analyses this.

## Team

Anna Dontchev, Jessika Rosén Dahlgren, Dargys Pérez, Ida Sjögren, Frida Arvidsson

