# Plant Species and Disease Detection

Upload or capture a photo of a leaf. The app tells you:

- **which plant it is**: grape, groundnut, guava or soybean
- **what is wrong with it**: a disease, insect damage, a nutrient deficiency, or "Healthy"

It uses a CNN (a type of deep learning model) built with TensorFlow/Keras. OpenCV prepares the images, and Streamlit provides the web page.

## What you need

- Windows with **Python 3.10** (TensorFlow does not work with Python 3.12 or newer)
- About 2 GB of free disk space
- The dataset (see Step 2)

## Step-by-step guide

### Step 1: Download this project

```
git clone https://github.com/rohit-944/Plant-Species-and-Disease-Detection.git
cd Plant-Species-and-Disease-Detection
```

### Step 2: Get the dataset

1. Download it from [Mendeley Data](https://data.mendeley.com/datasets/bsr2vzhrzr/2). It has 9,469 leaf photos.
2. Put the class folders inside a folder named `Datasets`, like this:

```
Plant-Species-and-Disease-Detection/
└── Datasets/
    ├── grape_healthy/
    ├── guava_scab/
    ├── soyabean_healthy/
    └── ... (41 folders in total)
```

The dataset is not in this repository because it is large.

### Step 3: Install the libraries

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` installs:

| Library | Used for |
|---|---|
| `tensorflow-cpu` (2.10 to 2.15) | building, training and running the CNN |
| `numpy` (below 2) | working with image arrays |
| `opencv-python` | reading, resizing and labelling photos |
| `streamlit` (1.22 or newer) | the web app |
| `ipykernel` | running the notebooks |

### Step 4: Train the model

There are two training notebooks. Pick one:

| Notebook | Saves | Use it when |
|---|---|---|
| `Notebook/TrainModel.ipynb` | `Model/Plant_Model.keras` | You want the simple basic model, easy to follow |
| `Notebook/TrainModel_Augmented.ipynb` | `Model/Plant_Model_v2.keras` | You want better predictions on new photos (**recommended**) |

1. Open the notebook in VS Code or Jupyter.
2. Choose the **Python 3.10** kernel.
3. Click **Restart**, then **Run All**.

Each step in the notebooks has a short explanation. Training takes a while on a CPU.

> Want a quick test? Lower the `epochs` number in the training cell (for example to 3).

### Step 5: Start the app

Double-click **`run_app.bat`**, or run this in the terminal from the project folder:

```
streamlit run src\app.py
```

Your browser opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop the app.

The app loads `Model/Plant_Model_v2.keras` if it exists, otherwise `Model/Plant_Model.keras`.

## How to use the app

The front page has two buttons:

| Button | What it does |
|---|---|
| **Select photo from device** | Choose a saved jpg, png, bmp or webp image |
| **Take photo** | Use your camera. Click *Clear photo* to take another |

The result page shows:
- the plant **species** and the **condition** (green = healthy, red = a problem)
- how **confident** the model is
- the **top 5 guesses** and the probability for each species
- a **Save result image** button, which downloads the photo with the answer written on it
- a **← Back to options** button

**Tips for good results:** use a clear, well-lit photo with one leaf filling most of the picture.

## Project files

```
Plant-Species-and-Disease-Detection/
├── Datasets/                      your training images (you add these, not in git)
├── Model/
│   ├── Plant_Model.keras          basic model (from TrainModel.ipynb)
│   └── Plant_Model_v2.keras       improved model (from TrainModel_Augmented.ipynb)
├── Notebook/
│   ├── TrainModel.ipynb           trains the basic model
│   └── TrainModel_Augmented.ipynb trains the improved model
├── src/
│   ├── app.py                     the Streamlit web app
│   └── predictor.py               prepares images and makes predictions
├── run_app.bat                    double-click to start the app
├── requirements.txt               list of libraries to install
└── README.md
```

## How it works

1. **OpenCV** reads your photo and resizes it to 128 × 128 pixels.
2. The **CNN** looks at the image and gives a probability for each of the 41 classes.
3. The class with the highest probability is the answer. The app turns it into a readable label such as "Guava, Scab + Insect Damage".

### Basic model (`TrainModel.ipynb`)

| Layer | What it does |
|---|---|
| Input 128 × 128 × 3 | The resized colour image |
| Rescaling | Changes pixel values from 0–255 to 0–1 |
| Conv2D 64 + MaxPool | Finds simple patterns such as edges and spots |
| Conv2D 32 + MaxPool | Finds more complex patterns |
| Conv2D 32 + MaxPool | Finds even more complex patterns |
| Flatten, Dense 128, Dense 64 | Combine the patterns to decide |
| Output 41, softmax | A probability for each class |

Loss: categorical cross-entropy. Optimizer: Adam. 10 epochs.

### Improved model (`TrainModel_Augmented.ipynb`)

| Layer | What it does |
|---|---|
| Input 128 × 128 × 3 | The resized colour image |
| Random flip, rotation, zoom, brightness, contrast | Changes each photo a little during training (off when predicting) |
| Rescaling | Changes pixel values from 0–255 to 0–1 |
| 3 × (Conv2D + BatchNormalization + MaxPool), 32/64/128 filters | Find patterns, with stable training |
| GlobalAveragePooling, Dropout 0.3 | Summarise the patterns, reduce memorising |
| Dense 128 | Combines the patterns to decide |
| Output 41, softmax | A probability for each class |

Loss: categorical cross-entropy. Optimizer: Adam. Up to 30 epochs, with early stopping after 5 epochs without improvement.

## Results

The basic model (10 epochs) scored:

| Test | Accuracy |
|---|---|
| Test images (20% split), all 41 classes | 94.1% |
| Test images, species only | 98.5% |
| Same photos, flipped | 17% |
| Same photos, brighter | 21% |
| Same photos, darker | 13% |
| Same photos, zoomed in | 33% |

The basic model is very good on photos that look like the dataset, but it fails when a photo is slightly different. It has memorised the dataset (overfitting), so photos from a phone or in different light can get the wrong answer. The improved notebook fixes this with data augmentation.

The 94.1% is also optimistic. Many photos in the dataset were taken seconds apart, so near-identical photos end up in both the training and the test images.

## Common problems

| Problem | Fix |
|---|---|
| `The trained model is missing` | Run all cells in one of the training notebooks first |
| `The term 'run' is not recognized` | Type `streamlit run src\app.py` (without `run` at the start) |
| `No module named tensorflow` | Activate the environment (`.venv\Scripts\activate`) and run `pip install -r requirements.txt` |
| `Could not find directory ../Datasets` | Put the dataset in a folder named `Datasets` (see Step 2) |
| `Shapes (None, 41) and (None, 4) are incompatible` | An old model is still in memory. Click **Restart**, then **Run All** |
| TensorFlow will not install | Check `python --version`. It must be 3.9, 3.10 or 3.11 |
| `numpy` errors after installing | Run `pip install "numpy<2"` |
| Training runs out of memory | In the notebook, change `batch_size=32` to `16` in both loading cells |
| Wrong answers on your own photos | Train with `TrainModel_Augmented.ipynb`, and use a clear photo of one leaf |

## Good to know

- Some dataset folder names have spelling mistakes (`dificiency`, `inseact`, `cholrophyl`, `millibug`). The folders keep their original names, and the app shows corrected labels.
- The dataset has 9,469 readable JPG images in 41 classes. Class sizes range from 23 (`grape_mineral_dificiency`) to 1,325 (`guava_healthy`), and 8 classes have fewer than 50 images, so predictions for those classes are less reliable.
- The photos are large (mostly 2000 × 1126 or 1126 × 634 pixels, both landscape and portrait). They are squeezed to 128 × 128 for the model, and decoding them makes the first training epoch slow.
- Five photos appear in both `groundnut_cercospora_arachidicola` and `groundnut_cercospora_personata`. This is a dataset issue and has almost no effect on training.
- The class order in `src/predictor.py` (`CLASS_NAMES`) must match the sorted folder names in `Datasets/`, which is the order `image_dataset_from_directory` uses.
