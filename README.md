# Breast Ultrasound: Does the Model Still Work in Another Hospital?

**Models are usually tested on patients from the hospital they learned from. These are trained in Brazil and then tested, unchanged, on images from Egypt. One of them looked almost perfect there, for the wrong reason.**

![Benign and malignant lesions from both hospitals](assets/cover.png)

*Real images. The outlines come with the data and were drawn by people.*

## The question

Ultrasound can show whether a lump in the breast is probably harmless (benign) or cancer (malignant). Many published models report excellent scores, but on images from the same source as the training images. Another hospital has other machines, other settings and other patients.

This project asks:

1. **How much accuracy is lost in the second hospital?**
2. **Which model travels better:** one built on 13 measurements a radiologist would recognise, or a network that looks at the picture?
   And do the measurements describe the lesion, or the person who drew the outline?
3. **Is the stated risk honest?** If the model says 30%, is it cancer in 30% of the cases?
4. **How does it compare with the radiologists' own rating** (BI-RADS) in the first hospital?

## The models

| Model | What it sees |
|---|---|
| **Drawn outline, logistic** | 13 measurements of shape, border, brightness, shadow and texture, based on the outline drawn by a person |
| **Drawn outline, forest** | The same 13 measurements, combined by 500 decision trees |
| **Oval, forest** | The same, but the drawn outline is first replaced by a plain oval of the same size, place and tilt |
| **Network** | The cut-out picture of the lesion, without the outline (ResNet-18, first trained on everyday photos) |
| **Oval forest and network** | The average of the two |

![Method](assets/method.png)

## Keeping the test honest

- **Patients never sit on both sides.** Most patients have two images. All images of a patient are always in the same part.
- **Copies are removed or counted together.** The second dataset contains copies of the same picture. In some cases the two copies have **opposite diagnoses**, for example `benign (433)` and `malignant (145)`. Those are removed. Other near-copies are treated as one patient when uncertainty is calculated.
- **Nothing is adjusted to the second hospital.** The alarm threshold and the risk scale are set in the first hospital.
- **Nothing is picked by its test score.** Every network trains for the same 12 rounds and the last version is used.

## Results

AUC says how well a model separates cancer from harmless lumps: 0.5 is a coin toss, 1 is perfect. The brackets show the 95% interval.

| Model | First hospital, unseen patients | Second hospital |
|---|---|---|
| Drawn outline, logistic | 0.933 (0.918 to 0.949) | 0.973 (0.959 to 0.986) |
| Drawn outline, forest | 0.926 (0.909 to 0.941) | **0.984** (0.972 to 0.994) |
| Oval, forest | 0.867 (0.844 to 0.889) | 0.828 (0.792 to 0.862) |
| **Network** | 0.916 (0.900 to 0.933) | **0.915** (0.888 to 0.940) |
| Oval forest and network | 0.924 (0.907 to 0.940) | 0.917 (0.890 to 0.941) |

![Curves and stated risk](results/results.png)

### The best score is a trap

The forest with drawn outlines got **better** in a hospital it had never seen. That should make anyone suspicious, so its measurements were tested one at a time:

| Measurement alone | First hospital | Second hospital |
|---|---|---|
| Border roughness of the outline | 0.897 | **0.988** |
| Solidity of the outline | 0.850 | **0.988** |
| Texture inside the lesion (correlation) | 0.722 | 0.735 |
| Shadow behind the lesion | 0.613 | 0.756 |

In the second hospital, the **shape of the hand-drawn line alone** gives away the diagnosis almost perfectly. These outlines were picked at random:

![Outlines from both hospitals](assets/outlines.png)

Cancers do tend to have irregular borders, but the contrast is far stronger in the second dataset than in the first. The likely reason is that harmless lumps were outlined quickly as smooth shapes and cancers in detail. How the outlines were made is not documented well enough to prove it.

Replacing every outline by an oval removes the drawing style. The score in the second hospital then falls from 0.984 to 0.828. Ovals also remove real information about the border, so the honest value for the measurements lies somewhere in between.

**If you use this dataset together with its outlines, check this first.**

### What else it shows

- **The network travels well.** It never sees the outline and loses nothing in AUC (0.916 and 0.915). In the second hospital it beats the oval forest by 0.09 (95% interval 0.06 to 0.12).
- **A stable AUC is not enough.** The alarm threshold was set to find 95% of the cancers in the first hospital. In the second it finds 96%, but the share of harmless lumps that are correctly left alone drops from 59% to 48%. The threshold would have to be set again.
- **The stated risk is slightly too high** in the second hospital in the middle range (right panel): where the average of both models says 44%, it is cancer in about 31%.
- **Radiologists in the first hospital** do about as well as the best models. Taking BI-RADS 4 or higher as an alarm, they find 93% of the cancers and leave 78% of the harmless lumps alone.

All numbers: [`results/summary.csv`](results/summary.csv), [`results/single_measurements.csv`](results/single_measurements.csv) and [`results/by_device.csv`](results/by_device.csv) (one row per ultrasound machine). The pull of each measurement in the logistic model is in [this figure](results/measurements.png).

## How to run

### 1. Set up

Needs Python 3.10 or newer.

```bash
git clone https://github.com/pr0ximaCent/breast-ultrasound-external-test.git
cd breast-ultrasound-external-test
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### 2. Check that it works

```bash
pytest                                  # made-up lesions with known shapes
python -m busdx.data                    # downloads both datasets (296 MB) and counts them
python -m busdx.experiment --quick
```

### 3. Run the experiment

```bash
python -m busdx.experiment
python -m busdx.evaluate
```

## Files

| Path | What it does |
|---|---|
| `busdx/data.py` | Downloads both datasets, finds copies and contradictory diagnoses |
| `busdx/features.py` | The 13 measurements, and the oval |
| `busdx/network.py` | The network and its training |
| `busdx/metrics.py` | AUC with confidence interval, threshold, honest risk |
| `busdx/experiment.py` | Five rounds in the first hospital, then the second hospital |
| `busdx/evaluate.py` | Tables and figures |
| `tests/` | For example: a rough outline must score rougher than a smooth one |
| `results/` | Predictions for every image, summary, figures |

## Ideas for changing it

- **Turn it around.** Train on the second hospital and test on the first.
- **No outline at all.** Even the network uses the outline to know where to cut. Add a step that finds the lesion by itself, and measure that outline instead.
- **A few local images.** How many labelled images from the second hospital are needed to correct the risk scale?
- **Hide the markers.** Some pictures contain measuring crosses placed by the examiner. Paint them over and see whether the network gets worse.

## Limitations

- This is a study of how models travel, **not a tool for diagnosis**.
- Every lesion was outlined by a person first. In practice that step would also need checking.
- The share of cancers in these collections is far higher than in real screening, so the stated risks don't apply there.
- The second dataset doesn't say which images belong to the same patient. Copies were found by comparing the pictures, and some may be missed.
- One second hospital is only one example of "elsewhere".

## Data

Both are downloaded by the code and are not stored in this repository.

- **BUS-BRA**, 1,875 images of 1,064 patients, National Cancer Institute, Rio de Janeiro: [doi:10.5281/zenodo.8231412](https://doi.org/10.5281/zenodo.8231412), CC BY 4.0. Gómez-Flores et al., *Medical Physics*, 2024
- **BUSI**, curated version, Baheya Hospital, Cairo: [doi:10.5281/zenodo.21128640](https://doi.org/10.5281/zenodo.21128640), CC BY 4.0. Original: Al-Dhabyani et al., *Data in Brief*, 2020
