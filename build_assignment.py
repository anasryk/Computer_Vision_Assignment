from pathlib import Path
import json
import cv2
import numpy as np
import nbformat as nbf


ROOT = Path(__file__).resolve().parent


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image: {path}")


def add_salt_pepper(image, seed, amount=0.018):
    rng = np.random.default_rng(seed)
    result = image.copy()
    if result.ndim == 2:
        h, w = result.shape
    else:
        h, w = result.shape[:2]
    count = int(h * w * amount)
    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)
    for y, x in zip(ys, xs):
        result[y, x] = 255 if rng.random() > 0.5 else 0
    return result


def generate_roll24(images):
    h, w = 620, 820
    scene = np.full((h, w, 3), (220, 230, 238), np.uint8)
    cv2.rectangle(scene, (80, 80), (740, 520), (95, 115, 125), -1)
    cv2.rectangle(scene, (120, 130), (700, 470), (205, 195, 172), -1)
    for row in range(155, 470, 70):
        for col in range(145, 700, 110):
            cv2.rectangle(scene, (col, row), (col + 62, row + 42), (60, 75, 82), -1)
            cv2.line(scene, (col, row + 21), (col + 62, row + 21), (175, 185, 190), 3)
    cv2.circle(scene, (410, 300), 75, (40, 155, 210), -1)
    cv2.putText(scene, "24", (362, 320), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (245, 245, 245), 5)
    for i in range(120):
        x = int(np.random.default_rng(24).integers(0, w))
        y = int(np.random.default_rng(i).integers(0, h))
        cv2.circle(scene, (x, y), 3, (20, 30, 40), -1)
    save(images / "roll24_building_scene.png", scene)

    noisy = add_salt_pepper(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), 24024)
    save(images / "roll24_filter_input.png", noisy)

    coins = np.full((620, 820, 3), 235, np.uint8)
    rng = np.random.default_rng(24)
    positions = [(180, 150), (390, 175), (610, 155), (250, 330), (470, 360), (680, 350), (330, 520), (550, 510)]
    radii = [86, 72, 82, 78, 88, 74, 82, 76]
    for (x, y), r in zip(positions, radii):
        cv2.circle(coins, (x, y), r, (155 + int(rng.integers(0, 20)), 155 + int(rng.integers(0, 20)), 155), -1)
        cv2.circle(coins, (x, y), r - 22, (205, 205, 205), -1)
        cv2.circle(coins, (x, y), 12, (90, 90, 90), -1)
    save(images / "roll24_coins.png", coins)

    texture = np.full((520, 700, 3), (185, 205, 215), np.uint8)
    for y in range(20, 500, 45):
        cv2.line(texture, (0, y), (700, y), (85, 130, 145), 2)
    for x in range(20, 700, 55):
        cv2.line(texture, (x, 0), (x, 520), (115, 150, 160), 2)
    cv2.rectangle(texture, (170, 110), (530, 410), (45, 75, 95), 8)
    cv2.putText(texture, "CV-24", (215, 280), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (245, 245, 245), 7)
    save(images / "roll24_feature_pair_a.png", texture)
    pair_b = cv2.warpAffine(texture, cv2.getRotationMatrix2D((350, 260), 8, 0.92), (700, 520),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(180, 180, 180))
    save(images / "roll24_feature_pair_b.png", pair_b)


def generate_roll21(images):
    h, w = 620, 820
    scene = np.full((h, w, 3), (215, 225, 210), np.uint8)
    cv2.rectangle(scene, (55, 60), (765, 560), (65, 95, 105), -1)
    cv2.rectangle(scene, (95, 100), (725, 520), (235, 220, 195), -1)
    for i in range(8):
        x1 = 130 + i * 78
        cv2.rectangle(scene, (x1, 140), (x1 + 46, 250), (20 + i * 5, 75 + i * 4, 95), -1)
        cv2.circle(scene, (x1 + 23, 310 + (i % 3) * 45), 28, (150, 90 + i * 8, 40), -1)
    cv2.line(scene, (100, 430), (720, 430), (40, 50, 55), 12)
    cv2.putText(scene, "ROLL 21", (245, 490), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (245, 245, 245), 5)
    save(images / "roll21_structural_scene.png", scene)

    noisy = add_salt_pepper(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), 21021)
    save(images / "roll21_filter_input.png", noisy)

    coins = np.full((620, 820, 3), (225, 228, 220), np.uint8)
    rng = np.random.default_rng(21)
    positions = [(210, 150), (445, 145), (650, 205), (300, 330), (535, 340), (180, 500), (420, 510), (660, 500)]
    radii = [78, 92, 70, 86, 76, 82, 90, 68]
    for (x, y), r in zip(positions, radii):
        cv2.circle(coins, (x, y), r, (75 + int(rng.integers(0, 35)), 145 + int(rng.integers(0, 25)), 175), -1)
        cv2.circle(coins, (x, y), r - 20, (180, 200, 210), -1)
        cv2.circle(coins, (x, y), 10, (35, 55, 65), -1)
    save(images / "roll21_coins.png", coins)

    texture = np.full((520, 700, 3), (70, 120, 150), np.uint8)
    rng = np.random.default_rng(2121)
    for i in range(55):
        x1 = int(rng.integers(0, 700))
        y1 = int(rng.integers(0, 520))
        x2 = int(rng.integers(0, 700))
        y2 = int(rng.integers(0, 520))
        color = tuple(int(v) for v in rng.integers(30, 230, 3))
        cv2.line(texture, (x1, y1), (x2, y2), color, int(rng.integers(2, 8)))
    cv2.rectangle(texture, (215, 155), (485, 365), (235, 235, 235), 10)
    cv2.putText(texture, "21", (290, 320), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (25, 45, 55), 9)
    save(images / "roll21_feature_pair_a.png", texture)
    pts1 = np.float32([[0, 0], [700, 0], [700, 520], [0, 520]])
    pts2 = np.float32([[25, 20], [680, 55], [645, 500], [80, 485]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    pair_b = cv2.warpPerspective(texture, matrix, (700, 520), borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(200, 200, 200))
    save(images / "roll21_feature_pair_b.png", pair_b)


def notebook(roll, title_name, main_name, filter_name, coins_name, pair_a_name, pair_b_name):
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python (.venv) Computer Vision",
            "language": "python",
            "name": "computer-vision-assignment",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    nb["cells"] = [
        nbf.v4.new_markdown_cell(f"# Computer Vision Practicals - Roll No. {roll}\n\n"
                                 "This executed notebook demonstrates all 16 required OpenCV practicals with separate local image assets."),
        nbf.v4.new_code_cell("import cv2\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom pathlib import Path\n\n"
                             "notebook_dir = Path.cwd()\n"
                             "images_dir = notebook_dir / 'images'\n"
                             "outputs_dir = notebook_dir / 'outputs'\n"
                             "outputs_dir.mkdir(parents=True, exist_ok=True)\n"
                             "plt.rcParams['figure.figsize'] = (10, 5)\n"
                             "print('OpenCV:', cv2.__version__)"),
    ]

    def add(title, explanation, code):
        nb["cells"].append(nbf.v4.new_markdown_cell(f"## {title}\n\n{explanation}"))
        nb["cells"].append(nbf.v4.new_code_cell(code))

    add("Practical 1: Gaussian Blur",
        "Gaussian blur reduces random noise by averaging nearby pixels with a weighted bell-shaped kernel.",
        f"bgr = cv2.imread(str(images_dir / '{filter_name}'))\n"
        "gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr\n"
        "blurred = cv2.GaussianBlur(gray, (7, 7), 1.2)\n"
        "cv2.imwrite(str(outputs_dir / '01_gaussian_blur.png'), blurred)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(blurred, cmap='gray'); ax[1].set_title('Gaussian Blur'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Noise is softened and fine detail is less sharp.')")

    add("Practical 2: Median Filtering",
        "Median filtering replaces each pixel by the median in its neighborhood. It is useful for salt-and-pepper noise.",
        "median = cv2.medianBlur(gray, 5)\n"
        "cv2.imwrite(str(outputs_dir / '02_median_filter.png'), median)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(median, cmap='gray'); ax[1].set_title('Median Filter'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Isolated bright and dark noise pixels are reduced while edges remain clearer.')")

    add("Practical 3: Histogram Equalization",
        "Histogram equalization spreads grayscale intensities to improve overall contrast.",
        "equalized = cv2.equalizeHist(gray)\n"
        "cv2.imwrite(str(outputs_dir / '03_histogram_equalization.png'), equalized)\n"
        "fig, ax = plt.subplots(1, 3)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(equalized, cmap='gray'); ax[1].set_title('Equalized'); ax[1].axis('off')\n"
        "ax[2].hist(gray.ravel(), 256, (0, 256), color='black', alpha=0.5)\n"
        "ax[2].hist(equalized.ravel(), 256, (0, 256), color='red', alpha=0.5)\n"
        "ax[2].set_title('Histograms'); plt.tight_layout(); plt.show()\n"
        "print('Result: Dark and bright regions have greater separation.')")

    add("Practical 4: CLAHE",
        "CLAHE enhances local contrast and limits amplification to avoid over-enhancing noise.",
        "clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)\n"
        "cv2.imwrite(str(outputs_dir / '04_clahe.png'), clahe)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(clahe, cmap='gray'); ax[1].set_title('CLAHE'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Small local details become easier to see.')")

    add("Practical 5: Bilateral Filtering",
        "Bilateral filtering smooths flat areas while preserving strong edges.",
        "bilateral = cv2.bilateralFilter(gray, 9, 75, 75)\n"
        "cv2.imwrite(str(outputs_dir / '05_bilateral_filter.png'), bilateral)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(bilateral, cmap='gray'); ax[1].set_title('Bilateral Filter'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: The image is smoother but edges remain more visible than in Gaussian blur.')")

    add("Practical 6: Frequency Domain Filtering (Fourier Transform)",
        "A Fourier transform represents the image by frequency. A circular low-pass mask removes high-frequency detail.",
        "f = np.fft.fft2(gray)\n"
        "shifted = np.fft.fftshift(f)\n"
        "rows, cols = gray.shape\n"
        "cy, cx = rows // 2, cols // 2\n"
        "yy, xx = np.ogrid[:rows, :cols]\n"
        "mask = ((yy - cy) ** 2 + (xx - cx) ** 2 <= (min(rows, cols) * 0.18) ** 2).astype(np.float32)\n"
        "filtered = np.fft.ifft2(np.fft.ifftshift(shifted * mask)).real\n"
        "filtered = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)\n"
        "cv2.imwrite(str(outputs_dir / '06_frequency_filter.png'), filtered)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(filtered, cmap='gray'); ax[1].set_title('Low-Pass Fourier'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Fine detail and noise are reduced in the frequency-filtered image.')")

    add("Practical 7: Sobel Edge Detection",
        "Sobel combines horizontal and vertical image gradients to show edge strength.",
        "sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)\n"
        "sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)\n"
        "sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))\n"
        "cv2.imwrite(str(outputs_dir / '07_sobel_edges.png'), sobel)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(sobel, cmap='gray'); ax[1].set_title('Sobel Edges'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Strong boundaries around objects and windows become visible.')")

    add("Practical 8: Canny Edge Detection",
        "Canny uses gradient, suppression, and hysteresis thresholds to produce thin, clean edges.",
        "canny = cv2.Canny(gray, 80, 180)\n"
        "cv2.imwrite(str(outputs_dir / '08_canny_edges.png'), canny)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(canny, cmap='gray'); ax[1].set_title('Canny Edges'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Thin edge curves outline important structures.')")

    add("Practical 9: Threshold-Based Segmentation",
        "Thresholding converts each pixel to foreground or background based on an intensity value.",
        "_threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)\n"
        "cv2.imwrite(str(outputs_dir / '09_threshold_segmentation.png'), binary)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(gray, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(binary, cmap='gray'); ax[1].set_title('Otsu Threshold'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: The scene is divided into two brightness-based regions.')")

    add("Practical 10: Watershed Segmentation",
        "Watershed separates touching objects by growing foreground regions between boundaries. Coins make this practical easy to inspect.",
        f"coins = cv2.imread(str(images_dir / '{coins_name}'))\n"
        "assert coins is not None\n"
        "coins_gray = cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY)\n"
        "_threshold, mask = cv2.threshold(coins_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)\n"
        "kernel = np.ones((3, 3), np.uint8)\n"
        "opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)\n"
        "sure_bg = cv2.dilate(opening, kernel, iterations=3)\n"
        "distance = cv2.distanceTransform(opening, cv2.DIST_L2, 5)\n"
        "_distance_threshold, sure_fg = cv2.threshold(distance, 0.48 * distance.max(), 255, 0)\n"
        "sure_fg = np.uint8(sure_fg)\n"
        "unknown = cv2.subtract(sure_bg, sure_fg)\n"
        "_count, markers = cv2.connectedComponents(sure_fg)\n"
        "markers = markers + 1\n"
        "markers[unknown == 255] = 0\n"
        "cv2.watershed(coins, markers)\n"
        "watershed = coins.copy()\n"
        "watershed[markers == -1] = (0, 0, 255)\n"
        "cv2.imwrite(str(outputs_dir / '10_watershed_segmentation.png'), watershed)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(cv2.cvtColor(coins, cv2.COLOR_BGR2RGB)); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(cv2.cvtColor(watershed, cv2.COLOR_BGR2RGB)); ax[1].set_title('Watershed'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Red boundaries separate touching circular objects.')")

    add("Practical 11: K-means Color Segmentation",
        "K-means clusters pixels by color and replaces each pixel with its cluster representative.",
        f"kmeans_bgr = cv2.imread(str(images_dir / '{main_name}'))\n"
        "pixels = kmeans_bgr.reshape((-1, 3)).astype(np.float32)\n"
        "criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)\n"
        "_compactness, labels, centers = cv2.kmeans(pixels, 5, None, criteria, 10, cv2.KMEANS_PP_CENTERS)\n"
        "segmented = centers[labels.flatten()].reshape(kmeans_bgr.shape).astype(np.uint8)\n"
        "cv2.imwrite(str(outputs_dir / '11_kmeans_segmentation.png'), segmented)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(cv2.cvtColor(kmeans_bgr, cv2.COLOR_BGR2RGB)); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)); ax[1].set_title('5-Cluster Result'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Similar colors are grouped into five compact visual regions.')")

    add("Practical 12: Harris Corner Detection",
        "Harris corner response is high where intensity changes in two directions, marking useful corner locations.",
        f"harris_src = cv2.imread(str(images_dir / '{pair_a_name}'), cv2.IMREAD_GRAYSCALE)\n"
        "harris_color = cv2.cvtColor(harris_src, cv2.COLOR_GRAY2BGR)\n"
        "response = cv2.cornerHarris(harris_src, blockSize=2, ksize=3, k=0.04)\n"
        "corners = harris_color.copy()\n"
        "corners[cv2.dilate(response, None) > 0.01 * response.max()] = (0, 0, 255)\n"
        "cv2.imwrite(str(outputs_dir / '12_harris_corners.png'), corners)\n"
        "fig, ax = plt.subplots(1, 2)\n"
        "ax[0].imshow(harris_src, cmap='gray'); ax[0].set_title('Original'); ax[0].axis('off')\n"
        "ax[1].imshow(cv2.cvtColor(corners, cv2.COLOR_BGR2RGB)); ax[1].set_title('Harris Corners'); ax[1].axis('off')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('Result: Red markers indicate detected corner locations.')")

    add("Practical 13: SIFT Detection and Description",
        "SIFT finds scale- and rotation-resistant keypoints and produces numerical descriptors for each keypoint.",
        f"sift_src = cv2.imread(str(images_dir / '{pair_a_name}'), cv2.IMREAD_GRAYSCALE)\n"
        "sift = cv2.SIFT_create()\n"
        "keypoints, descriptors = sift.detectAndCompute(sift_src, None)\n"
        "sift_output = cv2.drawKeypoints(sift_src, keypoints, None, flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)\n"
        "cv2.imwrite(str(outputs_dir / '13_sift_features.png'), sift_output)\n"
        "plt.imshow(sift_output, cmap='gray'); plt.title('SIFT Keypoints'); plt.axis('off'); plt.tight_layout(); plt.show()\n"
        "print(f'SIFT keypoints: {len(keypoints)}; descriptor shape: {None if descriptors is None else descriptors.shape}')")

    add("Practical 14: ORB Feature Detection and Matching",
        "ORB detects binary features quickly and uses descriptor matching to connect two related views.",
        f"orb_a = cv2.imread(str(images_dir / '{pair_a_name}'), cv2.IMREAD_GRAYSCALE)\n"
        f"orb_b = cv2.imread(str(images_dir / '{pair_b_name}'), cv2.IMREAD_GRAYSCALE)\n"
        "orb = cv2.ORB_create(nfeatures=1200)\n"
        "keypoints_a, descriptors_a = orb.detectAndCompute(orb_a, None)\n"
        "keypoints_b, descriptors_b = orb.detectAndCompute(orb_b, None)\n"
        "if descriptors_a is not None and descriptors_b is not None:\n"
        "    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)\n"
        "    good = [m for m, n in matches if m.distance < 0.75 * n.distance]\n"
        "else:\n"
        "    good = []\n"
        "orb_match = cv2.drawMatches(orb_a, keypoints_a, orb_b, keypoints_b, good[:80], None,\n"
        "                            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)\n"
        "cv2.imwrite(str(outputs_dir / '14_orb_matching.png'), orb_match)\n"
        "plt.imshow(orb_match, cmap='gray'); plt.title('ORB Matches'); plt.axis('off'); plt.tight_layout(); plt.show()\n"
        "print(f'Good ORB matches: {len(good)}')")

    add("Practical 15: BRISK Feature Detection",
        "BRISK is a binary feature detector that works over several scales and reports keypoints with binary descriptors.",
        f"brisk_src = cv2.imread(str(images_dir / '{pair_a_name}'), cv2.IMREAD_GRAYSCALE)\n"
        "brisk = cv2.xfeatures2d.BRISK_create()\n"
        "keypoints, descriptors = brisk.detectAndCompute(brisk_src, None)\n"
        "brisk_output = cv2.drawKeypoints(brisk_src, keypoints, None, flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)\n"
        "cv2.imwrite(str(outputs_dir / '15_brisk_features.png'), brisk_output)\n"
        "plt.imshow(brisk_output, cmap='gray'); plt.title('BRISK Keypoints'); plt.axis('off'); plt.tight_layout(); plt.show()\n"
        "print(f'BRISK keypoints: {len(keypoints)}; descriptor shape: {None if descriptors is None else descriptors.shape}')")

    add("Practical 16: Feature Matching with RANSAC",
        "RANSAC removes incorrect feature matches while estimating a geometric transformation between two images.",
        f"ransac_a = cv2.imread(str(images_dir / '{pair_a_name}'), cv2.IMREAD_GRAYSCALE)\n"
        f"ransac_b = cv2.imread(str(images_dir / '{pair_b_name}'), cv2.IMREAD_GRAYSCALE)\n"
        "orb = cv2.ORB_create(nfeatures=1500)\n"
        "points_a, desc_a = orb.detectAndCompute(ransac_a, None)\n"
        "points_b, desc_b = orb.detectAndCompute(ransac_b, None)\n"
        "matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)\n"
        "good = [m for m, n in matches if m.distance < 0.75 * n.distance]\n"
        "inlier_output = np.full((max(ransac_a.shape[0], ransac_b.shape[0]), ransac_a.shape[1] + ransac_b.shape[1], 3), 255, np.uint8)\n"
        "inlier_output[:ransac_a.shape[0], :ransac_a.shape[1]] = cv2.cvtColor(ransac_a, cv2.COLOR_GRAY2BGR)\n"
        "inlier_output[:ransac_b.shape[0], ransac_a.shape[1]:] = cv2.cvtColor(ransac_b, cv2.COLOR_GRAY2BGR)\n"
        "if len(good) >= 4:\n"
        "    src = np.float32([points_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)\n"
        "    dst = np.float32([points_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)\n"
        "    _homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)\n"
        "    inlier_matches = [good[i] for i in range(len(good)) if inliers is not None and inliers[i]]\n"
        "else:\n"
        "    inlier_matches = []\n"
        "inlier_output = cv2.drawMatches(ransac_a, points_a, ransac_b, points_b, inlier_matches, None,\n"
        "                                matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),\n"
        "                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)\n"
        "cv2.imwrite(str(outputs_dir / '16_ransac_feature_matching.png'), inlier_output)\n"
        "plt.imshow(cv2.cvtColor(inlier_output, cv2.COLOR_BGR2RGB)); plt.title('RANSAC Inlier Matches'); plt.axis('off'); plt.tight_layout(); plt.show()\n"
        "print(f'RANSAC inlier matches: {len(inlier_matches)}')")

    return nb


def write_notebook(root, roll, main_name, filter_name, coins_name, pair_a_name, pair_b_name):
    folder = root / f"Roll_No_{roll}"
    folder.mkdir(parents=True, exist_ok=True)
    nb = notebook(roll, f"Roll {roll}", main_name, filter_name, coins_name, pair_a_name, pair_b_name)
    path = folder / f"Computer_Vision_Roll_{roll}.ipynb"
    nbf.write(nb, path)


def main():
    for roll in (24, 21):
        (ROOT / f"Roll_No_{roll}" / "images").mkdir(parents=True, exist_ok=True)
        (ROOT / f"Roll_No_{roll}" / "outputs").mkdir(parents=True, exist_ok=True)

    generate_roll24(ROOT / "Roll_No_24" / "images")
    generate_roll21(ROOT / "Roll_No_21" / "images")

    write_notebook(
        ROOT, 24,
        "roll24_building_scene.png",
        "roll24_filter_input.png",
        "roll24_coins.png",
        "roll24_feature_pair_a.png",
        "roll24_feature_pair_b.png",
    )
    write_notebook(
        ROOT, 21,
        "roll21_structural_scene.png",
        "roll21_filter_input.png",
        "roll21_coins.png",
        "roll21_feature_pair_a.png",
        "roll21_feature_pair_b.png",
    )


if __name__ == "__main__":
    main()
