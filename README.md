# CPMirror: mirror-image cyclic peptide binder design

## Introduction

D-peptides and cyclic peptides are believed to be promising therapeutics, yet their *de novo* design is a challenge due to limited complex structure data of these two modalities. In CPMirror, we use [**AFI**](https://arxiv.org/pdf/2602.20176) (Axial Feature Injection) to generalize homo-chiral interface data to hetero-chiral design tasks, and employ the [**CPSea**](https://openreview.net/pdf?id=CfOsKx3jF8) dataset that utilizes intra-chain geometry informations for inter-chain cyclic binder design. Combining these two strategies under the UniMoMo framework, CPMirror represents the state-of-the-art generative model for mirror-image cyclic peptide binder design.

## Setup

### Environment

You can create and activate the environment using conda or mamba. We highly suggest using mamba for a quicker installation.

```bash
# To install mamba in base
conda install -n base -c conda-forge mamba -y

# To install CPMirror env using mamba
mamba env create -f env_cuda117.yaml --channel-priority flexible
conda activate CPMirror
```

### Trained Weights

This project is currently still private, please contact yangzy23@mails.tsinghua.edu.cn for trained weights. 

### Third-Party Packages

For evaluations after generation, we need some third-party packages to be installed. These include freesasa, PLIP, AutoDock Vina, and Pyrosetta. These are not included in the default environment file because our ranking protocol may not be the best. To adopt our pipeline, please run

```bash
# Activate the CPMirror environment first
conda activate CPMirror

# Install FreeSASA, PLIP, AutoDock Vina, APBS, and MGLtools
mamba install -y -c conda-forge freesasa plip vina apbs --channel-priority flexible
mamba install -y -c bioconda mgltools

# To avoid mgltools hack the python version
ln -sf $CONDA_PREFIX/bin/python3.9 $CONDA_PREFIX/bin/python

# Install PyRosetta installer
pip install pyrosetta-installer

# Install PyRosetta
python -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta(mirror=0)'
```
If the PyRosetta download is slow, try using different mirror

```bash
python -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta(mirror=1)'
```

Or maybe download to local from the website [https://graylab.jhu.edu/download/PyRosetta4/archive/release-quarterly/release/](https://graylab.jhu.edu/download/PyRosetta4/archive/release-quarterly/release/), and upload to the HPC, and then install it

```bash
conda activate CPMirror
pip install /hpc-cache-pfs/home/yangziyi/pyrosetta-*.whl
```

## Usage

### Generation

Generally, CPMirror takes a pocket as input and outputs a cyclic peptide binder, where the pocket is designated by a reference binder. 

Parameters and conditions are specified in a yaml file, with an example shown as below:

```yaml
dataset: 
  pdb_paths:
    - ./target.pdb # the path to the target PDB
  tgt_chains:
    - R # receptor chain, can use the format of ABC to set multiple chains as receptor
  lig_chains:
    - L # ligand chain, used for define the binding pocket
  pocket_threshold: 10.0 # from 10.0 to 20.0 A
templates:
  - class: CyclicPeptide 
    size_min: 10 # the length is [size_min, size_max)
    size_max: 17
sample_opt:
  cyclic_type: disulf # available: headtail, disulf, thioether, isopep

chirality: D       # choose from L and D
output_sdf: false  # optional; final outputs are PDB-only unless this is true
batch_size: 50 # how many structures to generate for one run, the CUDA memory constraints this
n_samples: 100 # how many designs we want in total
```

* We suppose the input structure is of L chirality.
* The length could be between 5 and 16 residues (5 and 16 are included). Please note that for disulf, thioether and isopep, the model will generate terminal cappings (ACE and NME) automatically, and these are also counted as two residues. So for these three types, the `size_min` should be [7,18], and the `size_max` should be [8,19].

Then we can run generation by:

```bash
python -m api.generate \
  --config path/to/config.yaml \
  --ckpt path/to/checkpoint.ckpt \
  --save_dir path/to/output/dir \
  --gpu 0 \
  --n_cpus num_processors
```

For `chirality: D`, CPMirror mirrors the input coordinates before generation and mirrors final outputs back automatically. `--n_cpus` is used for parallel input preparation and output writing.

If you don't have a reference binder, we suggest you to mannually add an atom with an atom name of CB, such as:

```text
ATOM    117  CB  CEN L  89      98.937 124.782 150.267  1.00117.59      A    C  
```

The model will define pockets based on the 20A radius ball around this atom. We recommand you to first generate about 10 designs using this virtual atom center, and select one designed complex as the input for larger-scale generation, in order to align with a pocket shape of peptides, and avoid missing possible interaction residues.

### Post Processing

Before ranking the raw designs, we first clean and relax generated structures. 

**For cleaning**, we

* Check the terminal residues are of desired types.
* Check no internal active residues that may interfere with the cyclization reaction.
* Check the homo-chirality of the generated peptides.
* Remove structures with incomplete ASP/GLU carboxylate side-chain atoms.
* Rename capping groups as ACE and NME.

These can be done automatically by running

```bash
python evaluation/clean.py \
  -i path/to/generated_pdbs \
  -o path/to/cleaned_pdbs \
  --prefix 1aho \
  --type disulf \
  --chirality D \
  --ligand_chain L \
  -p num_processors
```

Here you may add prefix to the designs, because all raw output files are named as a number, which may cause confusion when we have many targets. If we set --prefix 1aho, the cleaned files will be renamed to 1aho_0.pdb, 1aho_1.pdb, etc.

**For relaxing**, we use the cleaned structures, and run:

```bash
python evaluation/relax.py \
  -i path/to/cleaned_pdbs \
  -o path/to/relaxed_pdbs \
  --type disulf \
  --ligand_chain L \
  --static_receptor \
  --crop_receptor \
  --platform CUDA \
  -p num_processors
```

`--ligand_chain` is required. Receptor chains are automatically fixed by PDBFixer while the ligand chain is kept unchanged. Use `--static_receptor` to keep non-ligand heavy atoms fixed during minimization while allowing receptor hydrogens to move. For large targets, add `--crop_receptor` to minimize only receptor residues within a 20 A CA-distance shell around the ligand; this requires `--static_receptor`, and the output restores the full-length receptor from the input. Relaxed outputs are written without hydrogens. If OpenMM reports an unmatched residue template, the script will also print the corresponding chain and residue id when possible.

### Ranking

Please note that *in silico* ranking is still a hard question without a well-accepted answer. We provide our protocol here, but the correlation between these metrics and affinity is modest, and the enrichment fold has not been systematically evaluated.

We employed many third-party tools for ranking, please visit their websites for installing and using them. These include [PLIP](https://github.com/pharmai/plip), [Rosetta](https://rosettacommons.org/software/), [AutoDock Vina](https://vina.scripps.edu/), and [FreeSASA](https://freesasa.github.io/). Because we hardcode default paths to these tools in the following script, please check and modify the command-line arguments to align with your configuration.

Now for ranking, we run:

```bash
python evaluation/rank.py \
  -i relaxed_pdb_dir \
  -o results.csv \
  --receptor_chain R \
  --ligand_chain L \
  -p num_processors \
```

This will take a while to finish especially when your input structure (target) is large. The script will generate a csv that contains metrics used for ranking. Our current thresholds are:

* absBSA > 400
* relBSA > 0.25
* rosetta_ddg < -10
* rosetta_ddg_norepack < -20
* vina score < -5
* sc (shape complementary) > 0.55
* ec (electrostatic complementary) > 0.55
* buried_Hbonds < 5
* num(interaction) > 8
* num(H_bonds) > 3

Then we calculate Z_scores of `num(mainchain_Hbonds)`, and of `hotspot_occupoed weighted` among structures that pass the aforementioned thresholds. We use the sum of these two Z_scores for final ranking.

Again, this threshold has not been comprehensively evaluated, and different binding pockets will probably have different average values, because the geometry and surface properties of different pockets vary. We recommand you to adjust these thresholds adapatively.

## 📞 Contact

Thank you for your interest in our work! Please contact yangzy23@mails.tsinghua.edu.cn if you have any questions and advices.
