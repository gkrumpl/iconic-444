from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import csv

from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = {".png"}


@dataclass(frozen=True)
class Sample:
    path: Path
    category: str
    group: str
    cls: str
    target: int


def _resolve_root(dataset_root: Path) -> tuple[Path, Path]:
    # Accept either:
    # 1) <dataset_root>/iconic444/data, meta
    # 2) <dataset_root>/data, meta   (when user passes .../iconic444 directly)
    candidates = [dataset_root, dataset_root / "iconic444"]
    for base in candidates:
        meta = base / "meta"
        if meta.exists():
            data = base / "data"
            if data.exists():
                return data, meta
    raise FileNotFoundError(f"Could not find ICONIC-444 layout under: {dataset_root} " f"(expected meta/ and data/)")


def _read_version(meta_dir: Path) -> Optional[str]:
    vf = meta_dir / "VERSION.txt"
    if vf.exists():
        txt = vf.read_text(encoding="utf-8").strip()
        return txt or None
    return None


def _find_manifest(meta_dir: Path, version: Optional[str]) -> Optional[Path]:
    if version:
        p = meta_dir / f"manifest_{version}.csv"
        if p.exists():
            return p
    cands = sorted(meta_dir.glob("manifest_*.csv"))
    return cands[0] if cands else None


def _find_index(meta_dir: Path, version: Optional[str]) -> Optional[Path]:
    if version:
        p = meta_dir / f"index_{version}.txt"
        if p.exists():
            return p
    cands = sorted(meta_dir.glob("index_*.txt"))
    return cands[0] if cands else None


class ICONIC444Dataset(Dataset):
    def __init__(
        self,
        dataset_root: Union[str, Path],
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        version: Optional[str] = None,
        allowed_categories: Optional[Sequence[str]] = None,
        allowed_groups: Optional[Sequence[str]] = None,
        allowed_classes: Optional[Sequence[str]] = None,
        return_meta: bool = False,
        sort_images: bool = True,
        use_index: bool = True,
        remap_targets: bool = True,
    ):
        """
        Args:
            dataset_root: Either the parent that contains 'iconic444/', or the iconic444 root itself.
            transform (Optional[Callable], optional): _description_. Defaults to None.
            target_transform (Optional[Callable], optional): _description_. Defaults to None.
            version (Optional[str], optional): _description_. Defaults to None.
            allowed_categories (Optional[Sequence[str]], optional): _description_. Defaults to None.
            allowed_groups (Optional[Sequence[str]], optional): _description_. Defaults to None.
            allowed_classes (Optional[Sequence[str]], optional): _description_. Defaults to None.
            return_meta (bool, optional): _description_. Defaults to False.
            sort_images (bool, optional): _description_. Defaults to True.
            use_index: If True, prefer meta/index_<version>.txt for fast loading.
            remap_targets: If True (recommended), remap targets to 0..N-1 for the filtered subset.
        """
        self.dataset_root = Path(dataset_root)
        self.data_dir, self.meta_dir = _resolve_root(self.dataset_root)

        self.transform = transform
        self.target_transform = target_transform
        self.return_meta = return_meta
        self.sort_images = sort_images
        self.use_index = use_index
        self.remap_targets = remap_targets

        self.filter_categories = set(allowed_categories) if allowed_categories else None
        self.filter_groups = set(allowed_groups) if allowed_groups else None
        self.filter_classes = set(allowed_classes) if allowed_classes else None

        inferred_version = _read_version(self.meta_dir)
        self.version = version or inferred_version
        self.manifest_path = _find_manifest(self.meta_dir, self.version)

        # try fast-path using index file
        self.samples = []
        self.classes_full = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        if self.use_index:
            idx_path = _find_index(self.meta_dir, self.version)
            if idx_path and idx_path.exists():
                self.samples = self._build_samples_from_index(idx_path)
                print(f"Loaded ICONIC-444 dataset using index: {idx_path} ")

        if not self.samples:
            self.classes_full = self._build_classes()
            self.class_to_idx = {c: i for i, c in enumerate(self.classes_full)}
            self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
            self.samples = self._build_samples()

        if not self.samples:
            raise RuntimeError("No samples found in dataset.")

    def _matches_filters(self, category: str, group: str, cls: str) -> bool:
        if self.filter_categories and category not in self.filter_categories:
            return False
        if self.filter_groups and group not in self.filter_groups:
            return False
        if self.filter_classes is not None:
            full = f"{category}/{group}/{cls}"
            if (cls not in self.filter_classes) and (full not in self.filter_classes):
                return False
        return True

    def _build_classes(self) -> List[str]:
        classes_set = set()

        if self.manifest_path is not None and self.manifest_path.exists():
            with self.manifest_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    category = row["category"].strip()
                    group = row["group"].strip()
                    cls = row["class"].strip()
                    if self._matches_filters(category, group, cls):
                        classes_set.add(f"{category}/{group}/{cls}")
        else:
            for cat_dir in self.data_dir.iterdir():
                if not cat_dir.is_dir():
                    continue
                category = cat_dir.name
                for group_dir in cat_dir.iterdir():
                    if not group_dir.is_dir():
                        continue
                    group = group_dir.name
                    for class_dir in group_dir.iterdir():
                        if not class_dir.is_dir():
                            continue
                        cls = class_dir.name
                        if self._matches_filters(category, group, cls):
                            classes_set.add(f"{category}/{group}/{cls}")

        classes_full = sorted(classes_set)
        if not classes_full:
            where = str(self.manifest_path) if self.manifest_path else str(self.data_dir)
            raise RuntimeError(f"No classes found using source: {where}")
        return classes_full

    def _build_samples_from_index(self, index_path: Path) -> List[Sample]:
        """
        Index line format (whitespace separated):
          rel_path category group cls target

        - Applies filters while streaming
        - Optionally remaps targets to 0..N-1 for the filtered subset
        """
        samples = []
        classes_set = set()

        base = self.data_dir.parent
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) != 5:
                    raise RuntimeError(f"Invalid index line (expected 5 columns): {line}")

                rel_path, category, group, cls, target_str = parts
                if not self._matches_filters(category, group, cls):
                    continue

                path = base / rel_path
                target = int(target_str)

                if not path.is_file():
                    continue

                samples.append(Sample(path, category, group, cls, target))
                classes_set.add(f"{category}/{group}/{cls}")

        if not samples:
            return []

        # Build class mapping for the FILTERED subset
        self.classes_full = sorted(classes_set)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes_full)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

        # remap targets if needed
        if self.remap_targets:
            remapped_samples = []
            for s in samples:
                full = f"{s.category}/{s.group}/{s.cls}"
                new_target = self.class_to_idx[full]
                remapped_samples.append(Sample(s.path, s.category, s.group, s.cls, new_target))
            samples = remapped_samples

        samples.sort(key=lambda s: (s.category, s.group, s.cls, s.path.name))
        return samples

    def _build_samples(self) -> List[Sample]:
        samples: List[Sample] = []

        for full in self.classes_full:
            category, group, cls = full.split("/", 2)
            class_dir = self.data_dir / category / group / cls
            if not class_dir.exists():
                raise RuntimeError(f"Class directory not found: {class_dir}")

            target = self.class_to_idx[full]
            it = class_dir.iterdir()
            if self.sort_images:
                it = sorted(it)

            for img_path in it:
                if not img_path.is_file():
                    continue
                if img_path.name.startswith("."):
                    continue
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue
                samples.append(Sample(img_path, category, group, cls, target))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        target = s.target

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)

        if self.return_meta:
            return (
                img,
                target,
                {
                    "category": s.category,
                    "group": s.group,
                    "class": s.cls,
                    "path": str(s.path),
                },
            )
        return img, target

    def num_classes(self) -> int:
        return len(self.classes_full)

    def get_classnames(self) -> List[str]:
        return self.classes_full

    def get_class_to_idx(self) -> Dict[str, int]:
        return self.class_to_idx
