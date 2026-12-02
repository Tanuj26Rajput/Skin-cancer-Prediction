# Skin Image Classifier

An educational binary image-classification project built with TensorFlow and Streamlit.

## Setup

Use Python 3.10 or later, then install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The dataset should contain `Training` and `Testing` folders, each with `Cancer` and
`Non_Cancer` class folders.

## Train and save the model

The training script holds out 20% of `Training` for validation, evaluates on `Testing`,
and uses early stopping to help limit overfitting. Run this from the project directory,
replacing the dataset path with your local path:

```powershell
python model.py --dataset-dir "C:\path\to\Skin_Data"
```

The script trains for 10 epochs and saves the complete model as
`skin_cancer_model.keras` in this directory. Use `--epochs` or `--output` to override
the defaults.

## Start the Streamlit app

```powershell
streamlit run app.py
```

Upload a JPG, JPEG, or PNG image to view the model's class output and score. The app
requires `skin_cancer_model.keras` to exist in the project directory.

> **Medical disclaimer:** This experimental project is for educational use only. It
> is not a medical device and cannot diagnose or rule out skin cancer. Do not use it
> to make health decisions; consult a qualified healthcare professional about
> concerning skin lesions.