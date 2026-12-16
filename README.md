# LiDAR Forest Structural Analysis

**Ali Behrouz · Academic coursework project · December 2026**

Python-based analysis of LiDAR point clouds for individual-tree structural measurement and forest segmentation. The project investigates how point-cloud preprocessing, voxel resolution, graph regularization and stem-based refinement influence the extraction of tree geometry and forest structure.

Developed as part of laser-scanning (LiDAR) coursework in Geodesy and Geomatics Engineering at K. N. Toosi University of Technology (KNTU).

## Project overview

The project consists of two complementary workflows:

- **Individual-tree analysis:** manual isolation in CloudCompare, statistical outlier removal, voxelization, stem–crown separation, and estimation of tree height, crown dimensions, diameter at breast height (DBH), and geometric volumes.
- **Forest segmentation:** ground filtering, terrain modelling, height normalization, graph-based Cut Pursuit segmentation, comparison with canopy height model (CHM) watershed segmentation, and optional stem-based refinement.

The emphasis is on practical implementation, sensitivity analysis and visual interpretation of the results rather than the introduction of a new segmentation algorithm.

## 1. Individual-tree analysis

A target tree is manually isolated from the original point cloud using the Height Ramp, Cross Section and Segment tools in CloudCompare. The extracted cloud is then processed in Python using robust nearest-neighbour outlier filtering and voxel-grid reduction.

Two approaches to identifying the crown base are compared: a sustained increase in horizontal slice width (`width_jump`) and Otsu thresholding of voxel-centre heights (`otsu_z`). DBH is estimated using a RANSAC circle fit followed by robust least-squares refinement. Crown envelope and occupied-voxel volumes are also evaluated.

![Individual-tree structural analysis](assets/single_tree/05_tree_overview.png)

*Structural measurements of the selected coursework tree.*

### Voxel-size sensitivity

Eight voxel sizes (2, 3, 5, 8, 10, 15, 20 and 30 cm) are examined to assess the influence of spatial resolution on point-cloud representation and geometric measurements.

![Voxel-size sensitivity](assets/single_tree/06_voxel_size_sensitivity.png)

Representative measurements at a voxel size of 5 cm:

| Measurement | Width-profile method | Otsu method |
| --- | ---: | ---: |
| Tree height (m) | 10.213 | 10.213 |
| Crown-base height (m) | 1.500 | 4.786 |
| Mean crown width (m) | 10.222 | 9.986 |
| DBH (cm) | 28.508 | 28.508 |
| Crown convex-hull volume (m³) | 452.728 | 265.614 |
| Canopy occupied-voxel volume (m³) | 13.224 | 5.857 |

These coursework measurements illustrate the sensitivity of crown-related metrics to the selected crown-base definition. The convex hull represents a geometric envelope, not actual wood volume or biomass.

## 2. Forest segmentation

The forest workflow uses Cloth Simulation Filtering (CSF) to distinguish ground from vegetation, followed by digital terrain model (DTM) construction and calculation of height above ground (HAG). A weighted nearest-neighbour graph is constructed from the processed vegetation cloud for Cut Pursuit segmentation. A CHM-based watershed provides a comparison method.

The regularization parameter λ controls the penalty associated with segment boundaries. An exploratory sweep evaluates λ = 0.1, 0.3, 1, 3, 10, 30 and 100. Subsequent experiments investigate fixed values of 3 and 10, together with a stem-based refinement configuration at λ = 10.

![Cut Pursuit regularization sensitivity](assets/exploratory/21_cutpursuit_N_vs_lambda.png)

*Relationship between regularization and the number of segments in the exploratory run.*

![Cut Pursuit and watershed comparison](assets/segmentation_lam10/22_segmentation_vs_watershed.png)

*Comparison of graph-based segmentation and CHM watershed on the coursework point cloud.*

### Stem-based refinement

Potential stems are identified using clusters near breast height and supporting vertical evidence. These candidates guide the refinement of forest segments, with a nearest-stem assignment used for comparison.

![Stem-based refinement](assets/hybrid_lam10/23_stem_merge_comparison.png)

### Experimental configurations

| Configuration | Voxel size | λ | Stem refinement | Final segments |
| --- | ---: | ---: | --- | ---: |
| Exploratory sweep | 0.15 m | 0.1–100 | No | Varies |
| Fixed regularization | 0.10 m | 3 | No | 30 |
| Fixed regularization | 0.10 m | 10 | No | 19 |
| Hybrid configuration | 0.10 m | 10 | Yes | 24 |

Segment counts are descriptive results from this particular scene, not validated tree counts. Segment IDs are run-specific, and differences between configurations do not establish segmentation accuracy without independent reference data.

![Forest tree-height map](assets/segmentation_lam10/42_height_map_trees.png)

*Estimated heights of segmented vegetation objects.*

## Processing workflow

```mermaid
flowchart TD
    A[LiDAR point cloud] --> B[Manual tree extraction in CloudCompare]
    B --> C[Outlier removal and voxelization]
    C --> D[Stem and crown separation]
    D --> E[Structural measurements and sensitivity analysis]
    A --> F[Ground filtering and DTM]
    F --> G[Height normalization and vegetation filtering]
    G --> H[Cut Pursuit graph segmentation]
    G --> I[CHM watershed comparison]
    H --> J[Optional stem-based refinement]
    J --> K[Candidate selection and tree measurements]
    I --> K
    E --> L[Figures and quantitative outputs]
    K --> L
```

## Repository structure

```text
lidar-forest-structural-analysis/
├── README.md
├── assets/
│   ├── exploratory/          # Regularization and preprocessing experiments
│   ├── hybrid_lam10/         # Stem-refined segmentation at lambda = 10
│   ├── segmentation_lam3/    # Fixed lambda = 3
│   ├── segmentation_lam10/   # Fixed lambda = 10
│   ├── single_tree/          # Structural analysis and voxel sensitivity
│   │   └── cloudcompare/     # Interactive tree extraction screenshots
│   ├── preprocessing/        # Additional preprocessing screenshots
│   └── logos/                # Report graphics
├── data/
│   └── README.md             # Input data and availability
├── docs/
│   └── technical_report_and_methodolgy.pdf
└── src/
    ├── 01_single_tree.py
    ├── 02_forest_segmentation.py
    └── forest_utils.py
```

## Installation and usage

Python 3.12 is recommended. The following dependency versions were used in earlier Linux verification of the workflows. Native dependencies may require a compatible platform or build environment; Windows users can use WSL with Ubuntu if necessary.

```bash
python -m venv .venv
# Linux / WSL:
source .venv/bin/activate
# Windows PowerShell (instead of the preceding activation command):
# .\.venv\Scripts\Activate.ps1

python -m pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 matplotlib==3.9.4 laspy==2.5.4 lazrs==0.6.2 scikit-image==0.24.0
python -m pip install cloth-simulation-filter==1.1.7 pycut-pursuit==0.1.4
```

CloudCompare is used separately for manual point-cloud extraction. The Python scripts are invoked from the project root.

```bash
python src/01_single_tree.py --help
python src/02_forest_segmentation.py --help
```

### Single-tree analysis

Provide an authorized, manually isolated tree point cloud with adequate stem and crown coverage.

```bash
python src/01_single_tree.py --input data/single_tree.las --outdir outputs/single_tree --voxel 0.05 --method width_jump
```

Use `--method otsu_z` to select the alternative crown-base method for the summary.

### Forest analysis

The following examples reproduce the main parameter configurations from the coursework; replace the input path with your own authorized forest dataset containing ground and vegetation points.

```bash
# Exploratory regularization sweep
python src/02_forest_segmentation.py --input data/forest.las --outdir outputs/exploratory --voxel 0.15 --lambdas 0.1,0.3,1,3,10,30,100

# Fixed lambda = 3
python src/02_forest_segmentation.py --input data/forest.las --outdir outputs/segmentation_lam3 --voxel 0.10 --lambdas 3 --lam 3

# Fixed lambda = 10
python src/02_forest_segmentation.py --input data/forest.las --outdir outputs/segmentation_lam10 --voxel 0.10 --lambdas 10 --lam 10

# Stem-based refinement
python src/02_forest_segmentation.py --input data/forest.las --outdir outputs/hybrid_lam10 --voxel 0.10 --lambdas 10 --lam 10 --stem_merge
```

Use `--trees` to specify segment IDs after inspecting the candidate gallery for a particular run. The scripts generate figures, numerical summaries and point-cloud exports in the chosen output directory. Confirm from the run log that CSF and Cut Pursuit are active: the forest script can use alternative ground-filtering and watershed methods if native dependencies are unavailable.

## Technical report

The full Persian-language academic report documents the mathematical background, manual preprocessing, experimental settings, numerical results and interpretation.

**[Read the technical report (PDF)](docs/technical_report_and_methodolgy.pdf)**

## Data availability and limitations

The original LiDAR datasets were provided by the course instructor for educational use. Redistribution permission has not been established, so raw point clouds and extracted LAS/LAZ files are not included. See [data availability](data/README.md).

The figures and numerical values above describe the original coursework experiments. Exact reproduction requires the original authorized data, extraction settings and compatible runtime environment. Users can run the workflows on their own authorized metric Cartesian LAS/LAZ data. The scripts do not automatically reproject inputs.

The study is an academic case study rather than a field-validated forestry product. Results depend on sampling density, terrain modelling, voxel size and segmentation parameters. No independent field-reference measurements are available to establish absolute accuracy.

## Acknowledgments and references

This work acknowledges [Reza Pourali's LiDAR Individual-Tree Segmentation repository](https://github.com/Reza-pourali/lidar-individual-tree-segmentation) as a related coursework implementation and methodological reference. The present project includes a separate single-tree analysis, terrain normalization, graph segmentation experiments, and structural measurements. Third-party software and methods remain subject to their own licenses and attribution requirements.

1. Landrieu, L., & Obozinski, G. (2017). Cut Pursuit: Fast Algorithms to Learn Piecewise Constant Functions on General Weighted Graphs. *SIAM Journal on Imaging Sciences*, 10(4), 1724–1766. [DOI](https://doi.org/10.1137/17M1113436).
2. Li, W., Guo, Q., Jakubowski, M. K., & Kelly, M. (2012). A New Method for Segmenting Individual Trees from the Lidar Point Cloud. *Photogrammetric Engineering & Remote Sensing*, 78(1), 75–84. [DOI](https://doi.org/10.14358/PERS.78.1.75).
3. Zhang, W., et al. (2016). An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation. *Remote Sensing*, 8(6), 501. [DOI](https://doi.org/10.3390/rs8060501).
4. [CloudCompare documentation](https://www.cloudcompare.org/doc/wiki/).
5. [PyCut Pursuit](https://pypi.org/project/pycut-pursuit/0.1.4/).

## Citation

Behrouz, A. (2026). *LiDAR Forest Structural Analysis: Individual-Tree Measurement and Forest Segmentation from LiDAR Point Clouds*. Academic coursework project, K. N. Toosi University of Technology.

## Licensing

The intended license for project-owned software is GPL-3.0-only; the applicable license text and third-party notices must accompany any software distribution. This does not grant redistribution rights for institutional data, report content, figures, screenshots or logos. These materials remain subject to their respective rights and permissions.
