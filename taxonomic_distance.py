from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


try:
    from config import config
except Exception:
    
    config = {
        "data_filepath": "data/all_data.xlsx",
        "taxonomy_matrix_path": "data/Taxonomy_Distance_Matrix.xlsx",
    }


RESISTANCE_PREFIXES = [
    "extensive drug-resistant",
    "extensively drug-resistant",
    "carbapenem-resistant",
    "multidrug-resistant",
    "methicillin-resistant",
    "methicillin-sensitive",
    "drug-resistant",
]

DEFAULT_WEIGHTS = {
    "Genus": 3,
    "Species": 2,
    "Strain/Detail": 1,
}


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def split_taxonomy_name(full_name: str) -> Dict[str, str]:
    """
    Split a bacterial target label into Genus, Species, and Strain/Detail.
    """
    full_name = normalize_text(full_name)
    lower_name = full_name.lower()

    prefix = ""
    remainder = full_name

    for resistance_prefix in sorted(RESISTANCE_PREFIXES, key=len, reverse=True):
        if lower_name.startswith(resistance_prefix + " "):
            prefix = full_name[: len(resistance_prefix)]
            remainder = full_name[len(resistance_prefix) :].strip()
            break

    tokens = remainder.split()
    if not tokens:
        return {
            "Full Name": full_name,
            "Genus": "",
            "Species": "",
            "Strain/Detail": prefix.strip(),
        }

    genus = tokens[0]

    if len(tokens) >= 2 and tokens[1] and tokens[1][0].islower():
        species = f"{genus} {tokens[1]}"
        detail_tokens = tokens[2:]
    else:
        species = genus
        detail_tokens = tokens[1:]

    detail_parts = []
    if prefix:
        detail_parts.append(prefix)
    detail_parts.extend(detail_tokens)

    return {
        "Full Name": full_name,
        "Genus": genus,
        "Species": species,
        "Strain/Detail": " ".join(detail_parts).strip(),
    }


def hierarchical_distance(
    row_1: Mapping[str, Any],
    row_2: Mapping[str, Any],
    weights: Optional[Mapping[str, int]] = None,
) -> float:
    """
    Compute rule-based hierarchical distance between two bacterial labels.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    genus_1 = normalize_text(row_1["Genus"])
    genus_2 = normalize_text(row_2["Genus"])
    species_1 = normalize_text(row_1["Species"])
    species_2 = normalize_text(row_2["Species"])
    detail_1 = normalize_text(row_1["Strain/Detail"])
    detail_2 = normalize_text(row_2["Strain/Detail"])

    if genus_1 != genus_2:
        return float(weights["Genus"] + weights["Species"] + weights["Strain/Detail"])
    if species_1 != species_2:
        return float(weights["Species"] + weights["Strain/Detail"])
    if detail_1 != detail_2:
        return float(weights["Strain/Detail"])
    return 0.0


def load_species_names(
    input_data_file: str | Path,
    target_column: str = "Target Species",
) -> list[str]:
    input_data_file = Path(input_data_file)
    if not input_data_file.exists():
        raise FileNotFoundError(f"Input data file was not found: {input_data_file}")

    df_data = pd.read_excel(input_data_file)
    if target_column not in df_data.columns:
        raise ValueError(f"The input file must contain a '{target_column}' column.")

    species_names = (
        df_data[target_column]
        .dropna()
        .map(normalize_text)
        .replace("", np.nan)
        .dropna()
        .unique()
        .tolist()
    )

    return sorted(species_names)


def build_bacterial_hierarchy(species_names: Iterable[str]) -> pd.DataFrame:

    hierarchy_rows = [split_taxonomy_name(name) for name in species_names]
    df_hierarchy = pd.DataFrame(hierarchy_rows)

    if df_hierarchy.empty:
        raise ValueError("No bacterial target names were found.")

    return (
        df_hierarchy
        .drop_duplicates(subset=["Full Name"])
        .sort_values("Full Name")
        .reset_index(drop=True)
    )


def build_taxonomy_distance_matrix(
    df_hierarchy: pd.DataFrame,
    weights: Optional[Mapping[str, int]] = None,
) -> pd.DataFrame:

    if weights is None:
        weights = DEFAULT_WEIGHTS

    required_columns = {"Full Name", "Genus", "Species", "Strain/Detail"}
    missing_columns = required_columns - set(df_hierarchy.columns)
    if missing_columns:
        raise ValueError(f"Hierarchy table is missing required columns: {missing_columns}")

    n_rows = len(df_hierarchy)
    distance_matrix = np.zeros((n_rows, n_rows), dtype=np.float32)

    for i in range(n_rows):
        for j in range(i, n_rows):
            distance = hierarchical_distance(
                df_hierarchy.iloc[i].to_dict(),
                df_hierarchy.iloc[j].to_dict(),
                weights=weights,
            )
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

    np.fill_diagonal(distance_matrix, 0.0)

    return pd.DataFrame(
        distance_matrix,
        index=df_hierarchy["Full Name"],
        columns=df_hierarchy["Full Name"],
    )


def validate_distance_matrix(
    species_names: Iterable[str],
    distance_matrix: pd.DataFrame,
) -> Dict[str, Any]:

    species_names = sorted(normalize_text(name) for name in species_names)

    if distance_matrix.empty:
        raise ValueError("The taxonomy distance matrix is empty.")

    if distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError(f"Distance matrix must be square. Shape: {distance_matrix.shape}")

    numeric_values = distance_matrix.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)

    if np.isnan(numeric_values).any():
        first_nan = np.argwhere(np.isnan(numeric_values))[0].tolist()
        raise ValueError(f"NaN values found in distance matrix. First NaN position: {first_nan}")

    if not np.allclose(numeric_values, numeric_values.T, atol=1e-6):
        raise ValueError("Distance matrix is not symmetric.")

    if np.count_nonzero(np.diag(numeric_values)) != 0:
        raise ValueError("Distance matrix diagonal must contain only zeros.")

    matrix_labels = sorted(normalize_text(label) for label in distance_matrix.index.astype(str))
    missing_from_matrix = sorted(set(species_names) - set(matrix_labels))
    extra_in_matrix = sorted(set(matrix_labels) - set(species_names))

    if missing_from_matrix:
        raise ValueError(
            "Some bacterial target names are missing from the taxonomy matrix. "
            f"First missing names: {missing_from_matrix[:20]}"
        )

    return {
        "num_species": len(species_names),
        "matrix_shape": distance_matrix.shape,
        "missing_from_matrix": missing_from_matrix,
        "extra_in_matrix": extra_in_matrix,
        "nonzero_diagonal_entries": int(np.count_nonzero(np.diag(numeric_values))),
    }


def save_taxonomy_outputs(
    df_hierarchy: pd.DataFrame,
    distance_matrix: pd.DataFrame,
    hierarchy_output_file: str | Path,
    distance_output_file: str | Path,
) -> None:

    hierarchy_output_file = Path(hierarchy_output_file)
    distance_output_file = Path(distance_output_file)

    hierarchy_output_file.parent.mkdir(parents=True, exist_ok=True)
    distance_output_file.parent.mkdir(parents=True, exist_ok=True)

    df_hierarchy.to_excel(hierarchy_output_file, index=False)
    distance_matrix.to_excel(distance_output_file)


def build_and_save_taxonomy_files(
    input_data_file: str | Path,
    hierarchy_output_file: str | Path,
    distance_output_file: str | Path,
    target_column: str = "Target Species",
    weights: Optional[Mapping[str, int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:

    species_names = load_species_names(input_data_file, target_column=target_column)
    df_hierarchy = build_bacterial_hierarchy(species_names)
    distance_matrix = build_taxonomy_distance_matrix(df_hierarchy, weights=weights)
    diagnostics = validate_distance_matrix(species_names, distance_matrix)

    save_taxonomy_outputs(
        df_hierarchy=df_hierarchy,
        distance_matrix=distance_matrix,
        hierarchy_output_file=hierarchy_output_file,
        distance_output_file=distance_output_file,
    )

    return df_hierarchy, distance_matrix, diagnostics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    default_input_file = resolve_project_path(config.get("data_filepath", "data/all_data.xlsx"))
    default_distance_output = resolve_project_path(
        config.get("taxonomy_matrix_path", "data/Taxonomy_Distance_Matrix.xlsx")
    )
    default_hierarchy_output = default_distance_output.with_name("Bacterial_Hierarchy.xlsx")

    parser = argparse.ArgumentParser(
        description="Build bacterial hierarchy and taxonomy distance matrix Excel files."
    )
    parser.add_argument(
        "--input",
        default=str(default_input_file),
        help="Path to the main Excel dataset. Default: config['data_filepath']",
    )
    parser.add_argument(
        "--target-column",
        default="Target Species",
        help="Name of the bacterial target column in the input dataset.",
    )
    parser.add_argument(
        "--hierarchy-output",
        default=str(default_hierarchy_output),
        help="Output path for Bacterial_Hierarchy.xlsx.",
    )
    parser.add_argument(
        "--distance-output",
        default=str(default_distance_output),
        help="Output path for Taxonomy_Distance_Matrix.xlsx.",
    )
    return parser.parse_args()


def main() -> None:

    args = parse_args()

    input_data_file = Path(args.input)
    hierarchy_output_file = Path(args.hierarchy_output)
    distance_output_file = Path(args.distance_output)

    print("\n" + "=" * 60)
    print("BUILDING TAXONOMY DISTANCE MATRIX")
    print("=" * 60)
    print(f"Input data file:       {input_data_file}")
    print(f"Hierarchy output file: {hierarchy_output_file}")
    print(f"Distance output file:  {distance_output_file}")

    df_hierarchy, distance_matrix, diagnostics = build_and_save_taxonomy_files(
        input_data_file=input_data_file,
        hierarchy_output_file=hierarchy_output_file,
        distance_output_file=distance_output_file,
        target_column=args.target_column,
    )

    print("\nDiagnostics")
    print("-" * 60)
    print(f"Unique target species:       {diagnostics['num_species']}")
    print(f"Hierarchy rows:              {len(df_hierarchy)}")
    print(f"Distance matrix shape:       {diagnostics['matrix_shape']}")
    print(f"Non-zero diagonal entries:   {diagnostics['nonzero_diagonal_entries']}")
    print(f"Missing names from matrix:   {len(diagnostics['missing_from_matrix'])}")
    print(f"Extra names in matrix:       {len(diagnostics['extra_in_matrix'])}")

    print("\nSaved files")
    print("-" * 60)
    print(f"Hierarchy file: {hierarchy_output_file}")
    print(f"Distance file:  {distance_output_file}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
