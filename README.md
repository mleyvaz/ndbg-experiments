# NDBG — Neutrosophic Decision Boundary Geometry

Reproducible experiments for the paper:

> **Neutrosophic Decision Boundary Geometry: Smarandache Geometry, Paraconsistent Assessment, and Geometric Interpretability of ML Classifiers**
>
> Maikel Leyva-Vázquez1, Erick González-Caballero2, Lorenzo Cevallos-Torres3, Cristian Cornejo Gaete4* and Florentin Smarandache5

>
> ICASI 2026 

## Requirements

```bash
pip install numpy scikit-learn matplotlib scipy
```

## Experiments

### 1. UCI Benchmark (5 datasets)

```bash
python exp_wine_class1.py
```

Runs 5-fold stratified CV on 5 UCI datasets comparing MLP baseline vs NDBG:
- Breast Cancer Wisconsin (n=569, d=30)
- Wine class 1 vs rest (n=178, d=13)
- Digits even/odd (n=1797, d=64)
- Wine class 0 — negative control (n=178, d=13)
- Digits 0 vs 1 — negative control (n=360, d=64)

All results reproducible with `seed=42`.

### 2. Figure Generation (English)

```bash
python gen_figures_english.py
```

Generates:
- `Figure1_NDBG_RGB_EN.png` — RGB visualization of Φ(x)=(T,I,F) on Make Moons
- `Figure2_NDBG_Correlation_EN.png` — T,I,F correlation matrix + dN vs dEucl scatter

## License

MIT

## Citation

If you use this code, please cite the paper (BibTeX forthcoming upon publication).
