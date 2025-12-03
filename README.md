<div align="center">

<img src="assets/ICONIC_logo.png" width="50%" alt="ICONIC-444 logo">

<h1>ICONIC-444: A 3.1-Million-Image Dataset for OOD Detection Research</h1>

<h3>WACV 2026</h3>

<!-- Badges -->
[![ICONIC-444 License](https://img.shields.io/badge/ICONIC--444-CC%20BY--NC--SA%204.0-blue?logo=lock&logoColor=white)](#license)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](#license)
[![Paper](https://img.shields.io/badge/Paper-arXiv-orange)](https://www.arxiv.org/abs/2601.10802)
[![Dataset](https://img.shields.io/badge/Dataset-ICONIC--444-blue)](https://iconic444.kestrel-eye.com)
[![Images](https://img.shields.io/badge/Images-3.1M-brightgreen)](https://iconic444.kestrel-eye.com)

<!-- [![🤗 Dataset](https://img.shields.io/badge/HuggingFace-ICONIC--444-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/kestrel-eye/iconic-444) -->

</div>

---

## Overview

***ICONIC-444*** is a large-scale industrial image dataset designed for research on 
**image classification and post-hoc out-of-distribution (OOD) detection**.
The dataset comprises **3.1 million RGB images** spanning **444 fine-grained classes**,
captured using a prototype industrial sorting machine under realistic operating conditions.

ICONIC-444 is specifically structured to support:
- controlled **near- and far-OOD evaluation**,
- **fine- and coarse-grained class hierarchies**,
- reproducible benchmarking across multiple OOD difficulty levels.

---

## Paper abstract

Current progress in out-of-distribution (OOD) detection is limited by the lack of large, high-quality datasets with clearly defined OOD categories across varying difficulty levels (near- to far-OOD) that support both fine- and coarse-grained computer vision tasks.
To address this limitation, we introduce ICONIC-444 (Image Classification and OOD Detection with Numerous Intricate Complexities), a specialized large-scale industrial image dataset containing over 3.1 million RGB images spanning 444 classes tailored for OOD detection research.
Captured with a prototype industrial sorting machine, ICONIC-444 closely mimics real-world tasks.
It complements existing datasets by offering structured, diverse data suited for rigorous OOD evaluation across a spectrum of task complexities.
We define four reference tasks within ICONIC-444 to benchmark and advance OOD detection research and provide baseline results for 22 state-of-the-art post-hoc OOD detection methods.

---

## Dataset distribution

ICONIC-444 is distributed via an official, **metadata-driven and versioned** download pipeline designed for reproducibility, integrity verification, and scalable access.

### Official endpoints

- **Dataset landing page:**  
  https://iconic444.kestrel-eye.com

- **Metadata entry point (version index):**  
  https://iconic444.kestrel-eye.com/meta.json

- **Dataset license:**  
  https://iconic444.kestrel-eye.com/LICENSE.txt

- **Dataset readme:**  
  https://iconic444.kestrel-eye.com/README.txt

---

## Download mechanism

ICONIC-444 follows a **version-indexed, manifest-based distribution scheme**: meta.json → version entry → manifest → per-class ZIP archives

- `meta.json` enumerates all available dataset versions and identifies the current
  release via the `latest` field.
- Each version entry specifies:
  - the base download URL,
  - the associated manifest file,
  - the corresponding license and readme.
- The manifest enumerates all dataset classes together with archive filenames,
  file sizes, and SHA256 checksums.
- Each class is distributed as an individual ZIP archive: `<base_url>/blobs/<category>_<group>_<class>_<sha256>.zip`

This design enables partial downloads, checksum-based integrity verification,
and backward-compatible dataset extensions.

---

### Metadata schema

```json
{
  "latest": "<version>",
  "<version>": {
    "base_url": "<dataset root URL>",
    "blobs": "<relative blobs directory>",
    "manifest": "<manifest file>",
    "readme": "<dataset readme>",
    "license": "<license file>"
  }
}
```

---

### Recommended access method

For most users, we recommend using the **official downloader** provided in this repository.

The downloader:
- resolves `meta.json` automatically,
- downloads only required archives,
- verifies SHA256 integrity,
- reconstructs the original directory hierarchy.

```bash
git clone https://github.com/gkrumpl/iconic-444
cd iconic-444
python scripts/download_iconic444.py --out ./ICONIC-444
```

---

### Alternative access methods

Advanced users may download individual class archives directly from the URLs listed in the manifest referenced by `meta.json`.
In this case, users are responsible for assembling the directory structure and verifying data integrity.

---

## Dataset structure

After download and extraction with the official downloader, ICONIC-444 follows a **category / group / class** hierarchy:

```iconic444/
├── images/
│   ├── food/
│   │   ├── cereals/
│   │   │   ├── cereals_barley_flakes/
│   │   │   │   ├── 0a0f941016bcde305d823ab3c5d85dc1.png
│   │   │   │   ├── 0a038c815e201c6e08e27f7f5b44c0cf.png
│   │   │   │   └── ...
│   │   │   ├── cereals_broad_bean_flakes/
│   │   │   │   ├── 0a8ea9e82c0e2a6d2fda755ff50e04d9.png
│   │   │   │   ├── 0a50c2967285db855b1ea31bf2ba8071.png
│   │   │   │   └── ...
│   │   │   └── ...
│   │   ├── coffee_cocoa_beans/
│   │   │   ├── cocoa_bean/
│   │   │   │   ├── 0a4d97a2c5cb4be1d00f607135685496.png
│   │   │   │   ├── 0a10e38f378aa3942282e5742949a6ad.png
│   │   │   │   └── ...
│   │   │   └── ...
│   │   └── ...
│   ├── non_food/
│   │   └── ...
│   └── ...
├── meta/
│   ├── meta.json                  # actual metadata file used by downloader
│   ├── manifest_<version>.csv     # versioned manifest file
│   ├── extracted_<version>.json   # info about extracted files (used by downloader)
│   ├── index_<version>.txt        # versioned index file for dataset splits
│   ├── META_URLS.txt              # meta.json endpoint used by downloader
│   └── VERSION.txt                # downloaded dataset version
├── LICENSE.txt
└── README.txt
```

---

## Usage example

ICONIC-444 provides a lightweight PyTorch dataset wrapper that supports
fast indexed loading, hierarchical filtering, and optional metadata access.

### Basic usage

After downloading and extracting the dataset using the official downloader,
the dataset can be instantiated as follows:

```python
from iconic444.pytorch_dataset import ICONIC444Dataset
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

dataset = ICONIC444Dataset(
    dataset_root="ICONIC-444",   # root containing 'data/' and 'meta/'
    transform=transform,
    use_index=True,              # use precomputed index for fast loading
)

print("Number of samples:", len(dataset))
print("Number of classes:", dataset.num_classes())
```

By default, the dataset:

- resolves the dataset version from `meta/VERSION.txt`,
- uses the corresponding `index_<version>.txt` if available,
- remaps class labels to a contiguous range [0, N-1].

---

### Accessing hierarchical metadata

ICONIC-444 follows a category / group / class hierarchy.
Metadata can be returned alongside each sample by enabling return_meta:

```python
dataset = ICONIC444Dataset(
    dataset_root="ICONIC-444",
    transform=transform,
    return_meta=True,
)

image, target, meta = dataset[0]

print(meta)
# {
#   'category': 'food',
#   'group': 'cereals',
#   'class': 'cereals_barley_flakes',
#   'path': 'data/food/cereals/cereals_barley_flakes/xxx.png'
# }
```

---

<a id="license"></a>
## 🔒 License

### Dataset License – CC BY-NC-SA 4.0

The ICONIC-444 dataset (all images and annotations) is released under the
[Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Commercial use is strictly prohibited under this license. Please contact us if you are unsure whether your intended use qualifies as non-commercial, or if you require a commercial license.

---

### Code License – MIT

All **code** in this repository is released under the **MIT License**, allowing free use, modification, and redistribution.

> **Note:** The MIT license applies **only** to the code.
> The dataset remains licensed under **CC BY-NC-SA 4.0**.

---

## 📚 Citation

If you use ICONIC-444, please cite:

```bibtex
@inproceedings{krumpl2026iconic444,
  title     = {ICONIC-444: A 3.1-Million-Image Dataset for OOD Detection Research},
  author    = {Krumpl, Gerhard and Avenhaus, Henning and Possegger, Horst},
  booktitle = {In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2026}
}
```

## ✉️ Contact

- Questions and issues: open a GitHub issue.
- Licensing/partnership inquiries: email office@kestrel-eye.com.

## 🤝🏼 Acknowledgements
- The evaluation framework used in this project builds upon the [OpenOOD benchmark](https://github.com/Jingkang50/OpenOOD), incorporating modifications inspired by the refined version from [OOD-LabelNoise](https://github.com/glhr/ood-labelnoise).
