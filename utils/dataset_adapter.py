"""
Adaptateur : charge le dataset unique (dataset_cropped.npy) et produit
(results, meta) exactement compatibles avec le pipeline RF existant
(filter_data, extract_tiles, compute_global_extent, custom_plot, postprocess...).

Usage :
    from utils.dataset_adapter import InSARDataLoader
    loader = InSARDataLoader("dataset_cropped.npy", seed=42)
    results, meta = loader.load()

Structure produite :
- results[i] : dict avec date, satellite, interferogram, wrapped (1,H,W),
  unwrapped (1,H,W), coh, mask, fissures (géométries shapely),
  meta {transform, crs, bounds, pass, height, width, los, lambda,
        detrend, image_group, resolution, ...},
  nb_fissures, fissures_length_m
- meta : DataFrame indexé 0..n-1 (aligné avec results) avec les colonnes
  attendues : date, satellite, interferogram, pass, los_angle_deg, height,
  width, nb_fissures, fissures_length_m, resolution, wavelength, detrend,
  smooth, old_erupt_rmv, shifted, pass_detail, lambda, image_group, crs
"""

import random
from typing import Optional, Union, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.coords import BoundingBox
from rasterio.transform import Affine
from rasterio.crs import CRS
from shapely.geometry import LineString, Polygon


class InSARDataLoader:
    """DataLoader pour le dataset unique .npy (dict {i: entry})."""

    def __init__(self, data_path: str, seed: Optional[int] = None, verbose: int = 0):
        self.data_path = data_path
        self.seed = seed
        self.verbose = verbose

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        print(f"Chargement des données depuis: {data_path}")
        self.data = np.load(data_path, allow_pickle=True).item()
        print(f"✓ Données chargées: {len(self.data)} interférogrammes")

        # Pré-construire tous les results + le DataFrame meta
        self._all_results, self.df = self._build_results_and_meta()
        print(f"✓ DataFrame généré: {len(self.df)} interférogrammes")

        if verbose > 0:
            self._print_dataset_summary()

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    @staticmethod
    def _shapes_to_shapely(entry):
        """Convertit entry['shapes'] (arrays Nx2) en géométries shapely."""
        shapes = entry.get("shapes")
        if shapes is None:
            return []
        if not isinstance(shapes, (list, tuple)):
            shapes = [shapes]

        geom_type = str(entry.get("geometry_type", "POLYLINE")).upper()
        fissures = []
        for s in shapes:
            pts = np.asarray(s)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            try:
                if geom_type == "POLYGON" and len(pts) >= 3:
                    fissures.append(Polygon(pts))
                else:
                    fissures.append(LineString(pts))
            except Exception:
                continue
        return fissures

    @staticmethod
    def _make_transform_and_bounds(entry):
        """Construit l'Affine (origin haut-gauche, dy négatif) et la BoundingBox."""
        xmin, ymin, xmax, ymax = entry["bounding_box"]
        dx, dy = entry["pixel_size"]
        transform = Affine(abs(dx), 0.0, xmin,
                           0.0, -abs(dy), ymax)
        bounds = BoundingBox(left=xmin, bottom=ymin, right=xmax, top=ymax)
        return transform, bounds

    @staticmethod
    def _make_crs(entry):
        """CRS rasterio depuis 'crs' (EPSG:xxxx) ou 'crs_wkt'."""
        crs = entry.get("crs")
        if crs:
            try:
                return CRS.from_string(str(crs))
            except Exception:
                pass
        wkt = entry.get("crs_wkt")
        if wkt:
            try:
                return CRS.from_wkt(wkt)
            except Exception:
                pass
        return CRS.from_epsg(32740)  # défaut Réunion UTM 40S

    @staticmethod
    def _normalize_los(entry):
        """LOS -> liste de listes [[e, n, u], ...] (format attendu : los[0][2])."""
        los = entry.get("los")
        if los is None:
            return []
        los = np.asarray(los, dtype=float)
        if los.ndim == 1 and los.size >= 3:
            return [los[:3].tolist()]
        if los.ndim == 2 and los.shape[1] >= 3:
            return [row[:3].tolist() for row in los]
        return []

    @staticmethod
    def _normalize_pass(entry):
        """'Asc'/'Dsc' -> 'ASC'/'DSC' (format du pipeline d'origine)."""
        p = entry.get("orbit_pass")
        if p is None:
            return None
        p = str(p).strip().lower()
        if p.startswith("asc"):
            return "ASC"
        if p.startswith("d"):
            return "DSC"
        return p.upper()

    @staticmethod
    def _image_group(entry):
        """Groupe d'acquisition : header ('S1 S6 ASC') sinon satellite+pass."""
        header = entry.get("header")
        if header:
            return str(header).strip()
        sat = entry.get("satellite") or "UNK"
        op = entry.get("orbit_pass") or "UNK"
        return f"{sat}_{op}"

    # ------------------------------------------------------------------
    # Construction results + meta
    # ------------------------------------------------------------------
    def _build_results_and_meta(self):
        results, rows = [], []

        for key in sorted(self.data.keys()):
            entry = self.data[key]

            fissures = self._shapes_to_shapely(entry)
            nb_fissures = len(fissures)
            fissures_length = float(sum(g.length for g in fissures)) if fissures else 0.0

            transform, bounds = self._make_transform_and_bounds(entry)
            crs = self._make_crs(entry)
            los = self._normalize_los(entry)
            pass_type = self._normalize_pass(entry)
            image_group = self._image_group(entry)

            # Date : fissure match, sinon dérivée du group 'YYYY_MM[_DD]'
            date_str = entry.get("date")
            if date_str:
                date = pd.to_datetime(str(date_str))
            else:
                g = str(entry.get("group", "2000_01"))
                parts = g.split("_")[:3] + ["01", "01"]
                date = pd.to_datetime("-".join(parts[:3]))

            # Angle d'incidence depuis le LOS
            theta = np.degrees(np.arccos(los[0][2])) if los else np.nan

            lam = entry.get("lambda")
            lam = float(lam) if lam is not None else np.nan

            h, w = int(entry["height"]), int(entry["width"])
            dx, dy = entry["pixel_size"]
            resolution = (float(abs(dx)), float(abs(dy)))

            meta_dict = {
                "transform": transform,
                "bounds": bounds,
                "crs": crs,
                "pass": pass_type,
                "pass_details": entry.get("header"),
                "height": h,
                "width": w,
                "los": los,
                "wavelength": lam,
                "lambda": lam,
                "detrend": entry.get("detrend"),
                "smooth": None,
                "old_erupt_rmv": None,
                "shifted": None,
                "image_group": image_group,
                "resolution": resolution,
                "shape": (h, w),
                "eruption_group": entry.get("group"),
                "satellite": entry.get("satellite"),
            }

            wrapped = np.asarray(entry["wrapped"], dtype=np.float32)[np.newaxis, ...]
            unwrapped = np.asarray(entry["unwrapped"], dtype=np.float32)[np.newaxis, ...]

            results.append({
                "date": date,
                "satellite": entry.get("satellite"),
                "interferogram": entry.get("interferogram"),
                "wrapped": wrapped,
                "unwrapped": unwrapped,
                "coh": entry.get("coh"),
                "mask": entry.get("mask"),
                "fissures": fissures,
                "meta": meta_dict,
                "nb_fissures": nb_fissures,
                "fissures_length_m": fissures_length,
                "dataset_key": key,
            })

            rows.append({
                "date": date,
                "satellite": entry.get("satellite"),
                "interferogram": entry.get("interferogram"),
                "pass": pass_type,
                "los_angle_deg": theta,
                "height": h,
                "width": w,
                "nb_fissures": nb_fissures,
                "fissures_length_m": fissures_length,
                "resolution": resolution,
                "wavelength": lam,
                "detrend": entry.get("detrend"),
                "smooth": None,
                "old_erupt_rmv": None,
                "shifted": None,
                "pass_detail": entry.get("header"),
                "lambda": lam,
                "image_group": image_group,
                "eruption_group": entry.get("group"),
                "crs": str(crs) if crs else None,
                "dataset_key": key,
            })

        df = pd.DataFrame(rows)
        return results, df

    def _print_dataset_summary(self):
        print("\n" + "=" * 80)
        print("RÉSUMÉ DU DATASET")
        print("=" * 80)
        print(f"Nombre total d'interférogrammes: {len(self.df)}")
        print(f"Dates: {self.df['date'].nunique()} "
              f"(de {self.df['date'].min().date()} à {self.df['date'].max().date()})")
        print(f"Satellites: {', '.join(sorted(self.df['satellite'].dropna().unique()))}")
        print(f"Passes: {', '.join(sorted(self.df['pass'].dropna().unique()))}")
        print(f"Image groups: {self.df['image_group'].nunique()}")
        print(f"Total fissures: {int(self.df['nb_fissures'].sum())}")
        print("=" * 80 + "\n")

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def load(
        self,
        satellites: Optional[Union[str, List[str]]] = None,
        pass_type: Optional[str] = None,
        date: Optional[str] = None,
        date_range: Optional[Tuple[str, str]] = None,
        detrend: Optional[bool] = None,
        image_group: Optional[str] = None,
        one_per_group: bool = False,
        return_metadata: bool = True,
        **_,  # ignorer les filtres non supportés (smooth, wavelength...)
    ):
        """Retourne (results, meta) filtrés, avec meta ré-indexé 0..n-1 aligné sur results."""
        df = self.df.copy()

        if satellites is not None:
            if isinstance(satellites, str):
                satellites = [satellites]
            df = df[df["satellite"].isin(satellites)]

        if pass_type is not None:
            df = df[df["pass"] == pass_type]

        if date is not None:
            df = df[df["date"] == pd.to_datetime(date)]

        if date_range is not None:
            d0, d1 = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            df = df[(df["date"] >= d0) & (df["date"] <= d1)]

        if detrend is not None:
            df = df[df["detrend"] == int(detrend)]

        if image_group is not None:
            df = df[df["image_group"] == image_group]

        if one_per_group and not df.empty:
            df = (df.groupby(["date", "image_group"], group_keys=False)
                    .apply(lambda x: x.sample(n=1, random_state=self.seed)))

        # results filtrés dans l'ordre du df, puis ré-indexation alignée 0..n-1
        results = [self._all_results[i] for i in df.index]
        df = df.reset_index(drop=True)

        if return_metadata:
            return results, df
        return results