# Computer Vision Practical Assignment

This project contains separate, locally stored image collections and executed notebooks for Roll Nos. 24 and 21. Both notebooks demonstrate the same 16 OpenCV practicals; the source image files are different for each student.

## Environment setup

From the project directory, create and activate the virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name computer-vision-assignment --display-name "Python (.venv) Computer Vision"
```

Only `opencv-contrib-python` is installed because it includes the regular OpenCV functionality as well as contrib modules. Do not install `opencv-python` beside it.

## Open and execute the notebooks

Open either `.ipynb` in VS Code or start Jupyter from this project directory:

```powershell
.\.venv\Scripts\Activate.ps1
python -m jupyter notebook
```

Select **Python (.venv) Computer Vision** as the notebook kernel. To reproduce the saved outputs from a terminal:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace .\Roll_No_24\Computer_Vision_Roll_24.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace .\Roll_No_21\Computer_Vision_Roll_21.ipynb
```

## Practical overview

Each notebook gives an easy-English explanation, loads and displays its original local image, runs the algorithm, displays and compares the result, and saves processed images under that student's `outputs` folder.

1. **Gaussian Blur** — smooths noise using a Gaussian kernel.
2. **Median Filtering** — removes speckle noise while preserving edges.
3. **Histogram Equalization** — improves grayscale contrast.
4. **CLAHE** — improves local contrast with a clip limit.
5. **Bilateral Filtering** — smooths while retaining strong edges.
6. **Frequency Domain Filtering** — applies a low-pass mask to Fourier coefficients.
7. **Sobel Edge Detection** — estimates horizontal and vertical intensity changes.
8. **Canny Edge Detection** — detects thin, connected edges.
9. **Threshold-Based Segmentation** — separates foreground by intensity.
10. **Watershed Segmentation** — separates touching coin-like objects.
11. **K-means Color Segmentation** — groups pixels into color clusters.
12. **Harris Corner Detection** — marks corner-like image locations.
13. **SIFT Detection and Description** — finds scale-invariant keypoints and descriptors.
14. **ORB Feature Detection and Matching** — detects binary features and matches two views.
15. **BRISK Feature Detection** — finds keypoints and binary descriptors.
16. **Feature Matching with RANSAC** — estimates a geometric transform from matched features.

Images are kept in each student's `images` directory. Generated output images are kept separately in each student's `outputs` directory.
