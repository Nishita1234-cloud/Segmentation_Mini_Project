# Hippocampus Segmentation — Mini Project

A mini-project for learning how to tune augmentation in medical image segmentation models, using a 3D U-Net to segment the anterior and posterior hippocampus.

## Goal & Introduction

This mini-project was built to get familiar with tuning hyperparameters in segmentation models — specifically augmentation. Augmentation is one of the most important factors to tune, since it helps a model generalize to scans with slight variation from the training data rather than just memorizing it.

I split the augmentation experiments into three categories:

- **None** — no augmentation
- **Light** — geometric transforms only (flip, rotation, scaling)
- **Heavy** — geometric transforms + intensity transforms (noise, blur, gamma)

I chose a U-Net to segment the anterior and posterior hippocampus. Every transform parameter is either baed on published research or based on the values used by nnU-Net, the leading model on this task, adapted for this dataset's specific acquisition properties.

## Methods

### Dataset

This project uses the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) hippocampus dataset. Per the MSD documentation, it contains 394 MRI volumes (263 training, 131 testing). The task is to segment the anterior and posterior hippocampus.

Per the dataset documentation (Antonelli et al., 2022; Simpson et al., 2019), the cohort includes individuals with non-affective psychotic disorders (schizophrenia, schizoaffective disorder, schizophreniform disorder). All data was collected at Vanderbilt University; participants had no history of significant medical or neurological conditions, head trauma, or current substance use or dependence. Scans were acquired on a Philips Achieva scanner using a 3D T1-weighted MPRAGE protocol (TI/TR/TE = 860/8.0/3.7 ms), producing 170 sagittal slices at 1.0 mm³ voxel resolution (Simpson et al., 2019).

### Augmentations

*Note: I did not implement every augmentation type in nnU-Net's pipeline (e.g. elastic deformation, low-resolution simulation). This project is meant to build an understanding of a smaller set of augmentations and how/why they're applied, so I kept the scope intentionally simple.*

| Transform | This project | nnU-Net default | Probability |
|---|---|---|---|
| Flip | Left–right axis only | All 3 axes | 0.5 |
| Rotation | ±10° on all axes | ±30° (3D patches) | 0.2 |
| Scale | U(0.81, 1.14) | U(0.7, 1.4) | 0.2 |
| Gaussian noise | U(0, 0.05) | U(0, 0.1) | 0.15 |
| Gaussian blur | kernel width U(0.5, 1.5) | kernel width U(0.5, 1.5) | 0.1 (effective) |
| Gamma | U(0.85, 1.15) | U(0.7, 1.5) | 0.15 |

**Flip.** The brain — including the hippocampus — is split into left and right hemispheres, and left/right hippocampal morphology is similar enough that a left-right mirror flip represents real anatomical symmetry. I used a random flip across the left-right axis with probability 0.5. This differs slightly from nnU-Net's design, which flips independently across all three axes.

**Rotation.** Prabhu et al. (2021) measured real, uncorrected brain MRI tilt across three orthogonal directions and found mean tilt angles of 6.2° ± 3.94° (X-axis, pitch), 2.35° ± 2.61° (Z-axis, yaw), and 5° ± 4.36° (Y-axis, roll). Roughly one standard deviation above the mean lands around 9–10° for the X and Y axes and around 5° for the Z axis. To keep all axes consistent and avoid major distortion, I used a random rotation of U(-10°, 10°) on all axes with probability 0.2 — narrower than nnU-Net's U(-30°, 30°) default for 3D patches at the same probability.

**Scaling.** Honeycutt and Smith (1995) report normal adult hippocampal volumes of roughly 2.90 cm³ (right) and 2.78 cm³ (left); Ismail et al. (2017) report comparable values of 2.629 ± 0.424 cm³ (~16% variation) and 2.578 ± 0.437 cm³ (~17% variation) for right and left hippocampus in normal adults aged 20–80. In an older adult population (70.6 ± 5.1 years), McHugh et al. (2007) report right and left hippocampal volumes of 3.68 ± 0.42 cm³ (~11% variation) and 3.48 ± 0.43 cm³ (~12% variation). Separately, schizophrenia patients show on average 4.10% lower hippocampal volume than healthy controls (van Erp et al., 2016). Averaging across these right/left estimates gives roughly 13.5–14.5% variation, so I used ~15% as the upper bound and ~4% (the schizophrenia-cohort shift) as the lower bound, yielding a random scale of U(0.81, 1.14) at probability 0.2 — narrower than nnU-Net's default of U(0.7, 1.4) at the same probability.

**Gaussian noise.** This dataset was acquired on a Philips Achieva scanner, which — like most modern structural MRI acquisition — uses a multi-channel phased-array head coil rather than a single coil. As the number of combined channels increases, the resulting noise distribution's degrees of freedom increase with it and converges toward a Gaussian shape. nnU-Net's own default augmentation also uses plain Gaussian noise (Isensee et al., 2021), drawn from U(0, 0.1) at probability 0.15. Since this dataset is single-scanner, single-protocol MRI, I narrowed the noise range to U(0, 0.05), keeping the probability at 0.15.

**Gaussian blur.** nnU-Net triggers blur with probability 0.2 per sample, then independently with probability 0.5 per modality present in that sample. With a single modality, that second draw only ever happens once, so the effective probability an eligible sample gets blurred is 0.2 × 0.5 = 0.1. I kept nnU-Net's kernel width of U(0.5, 1.5) but set the probability directly to this effective rate of 0.1 (Isensee et al., 2021).

**Gamma.** Even with a fixed scanner and standardized 3D T1-weighted MPRAGE protocol, modest nonlinear intensity differences can still arise from acquisition-related factors. Gamma augmentation simulates this variation, encouraging the network to rely more on spatial and morphological features than on exact voxel intensities. nnU-Net's default gamma range is U(0.7, 1.5) at probability 0.15 (Isensee et al., 2021); since this dataset comes from one scanner and one fixed protocol, acquisition-driven contrast variability is likely smaller than what nnU-Net's default assumes, so I narrowed the range to U(0.85, 1.15) while keeping the probability at 0.15.

### Model

A standard 3D residual U-Net with 5 resolution levels, starting at 16 feature channels and doubling at each level. Downsampling between levels used a stride of 2, with 2 residual blocks per resolution level. Loss function: Dice + Cross-Entropy.

## Evaluation

The goal of this analysis was to compare light vs. heavy augmentation on anterior vs. posterior hippocampus segmentation, and to compare anterior vs. posterior segmentation quality within each method. All results use the checkpoint with the best validation performance for each condition.

Because the same validation cases are reused across comparisons (light vs. heavy on the same cases; anterior vs. posterior on the same cases) and scores are often skewed, all comparisons use the **Wilcoxon signed-rank test** (paired, non-parametric).

**Metrics used:**

- **Dice score** — overall overlap between the predicted segmentation and ground truth.
- **Hausdorff Distance (HD95)** — worst-case boundary disagreement between prediction and ground truth.
- **Average Surface Distance (ASD)** — typical (average) boundary error across the whole segmentation.
- **Sensitivity** — how much of the true region of interest was detected (recall).
- **Precision** — of everything the model labeled as hippocampus, how much was correct.
- **Relative volume difference (RVD)** — how much the predicted volume differs from the true volume, as a percentage.

## Results

*(informally presented — full statistical output in the raw results doc linked below)*

**Overfitting behavior.** The no-augmentation model overfits noticeably: training Dice reaches ~0.98 while validation Dice plateaus around 0.80. Light and heavy augmentation both close this gap by a similar amount, landing at roughly the same validation performance (~0.83–0.84 Dice) despite fitting the training set differently — heavy fits training data least tightly of the three, since it has the most aggressive augmentation.

**Light vs. heavy augmentation, per region:**

- Dice, HD95, and ASD showed no significant difference between light and heavy for either anterior or posterior (all p > 0.45) — overall overlap and boundary distance were statistically indistinguishable between augmentation levels.
- Anterior sensitivity was significantly different (p = 0.0054): light higher than heavy (mean 0.870 vs. 0.860; median 0.876 vs. 0.869).
- Anterior precision was significantly different (p = 0.0026): heavy higher than light (mean 0.834 vs. 0.824; median 0.860 vs. 0.845).
- Anterior RVD was significantly different (p = 0.0010): light showed larger over-segmentation than heavy (mean +6.32% vs. +3.92%; median +3.76% vs. +2.88%).
- Posterior precision was significantly different (p = 0.0414): light higher than heavy (mean 0.832 vs. 0.826; median 0.842 vs. 0.831).
- Posterior sensitivity and RVD showed no significant difference between methods.
- *Caveat:* for posterior RVD under heavy augmentation, the mean (+3.49%) and median (−0.49%) point in opposite directions, suggesting a small number of outlier cases pull the mean upward while the typical case is close to zero. This comparison was not significant, so it doesn't affect the conclusions above.

**Anterior vs. posterior, within each augmentation level:**

- Dice, HD95, and RVD showed no significant difference between anterior and posterior in either light or heavy (all p > 0.19) — overall overlap and volume accuracy were comparable across regions.
- ASD showed a significant difference in both light (p = 0.0012) and heavy (p = 0.0049): anterior boundary error was larger (worse) than posterior in both (light: mean 0.649 vs. 0.569; heavy: mean 0.649 vs. 0.584).
- Sensitivity showed a significant difference under light augmentation only (p = 0.0278): anterior higher than posterior (mean 0.870 vs. 0.848). Not significant under heavy (p = 0.3021).
- Precision showed no significant difference between anterior and posterior in either condition.

## Conclusion

Light and heavy augmentation produced nearly identical Dice, HD95, and ASD scores. This likely comes down to two things. First, light and heavy share the same geometric transforms (flip, rotation, scaling); heavy just adds a few intentionally subtle intensity changes (noise, blur, gamma) on top, given this is single-scanner, single-protocol data — the extra augmentation in heavy may simply not differ enough from light to change accuracy. Second, Dice blends two things together: how much true tissue the model catches, and how much extra tissue it wrongly includes. When those two shift in opposite directions — as they did here — they can cancel out and leave Dice looking unchanged, even though the two methods aren't actually making the same mistakes.

The posterior hippocampus was segmented with a more accurate boundary than the anterior in both methods, which looks like an anatomical effect rather than an augmentation effect, since it held regardless of augmentation level. The anterior hippocampus has a more complex, curved shape and sits close to other brain structures, making its edges inherently harder to pin down precisely — both for the model and likely for whoever labeled the ground truth. The posterior hippocampus is thinner but more uniformly shaped, giving the model a cleaner, more consistent boundary to learn.

The sensitivity/precision/RVD differences between light and heavy in the anterior region are consistent with a plausible explanation (not directly proven by this experiment): the intensity augmentations in heavy (noise, blur, gamma) likely made the model less reliant on small, precise intensity cues right at the tissue boundary, since those cues were less consistent during training. That would make the model more cautious about labeling uncertain edge voxels as hippocampus — slightly lower sensitivity, but higher precision and volume estimates closer to the true value. Light augmentation, without that intensity variation, lets the model lean more on those same fine intensity cues, so it includes more ambiguous boundary tissue — catching more true hippocampus, but also pulling in more tissue that isn't actually there.

## Limitation: 
THE same validation set was used both to select the best checkpoint during training and to report final metrics, which introduces a mild optimistic bias in absolute performance, however this applies equally across all three augmentation conditions. This was mainly done due to compute time and resources. 

## References

Antonelli, M., Reinke, A., Bakas, S., Farahani, K., Kopp-Schneider, A., Landman, B. A., Litjens, G., Menze, B., Ronneberger, O., Summers, R. M., van Ginneken, B., Bilello, M., Bilic, P., Christ, P. F., Do, R. K. G., Gollub, M. J., Heckers, S. H., Huisman, H., Jarnagin, W. R., McHugo, M. K., … Cardoso, M. J. (2022). The Medical Segmentation Decathlon. *Nature Communications, 13*(1), 4128. https://doi.org/10.1038/s41467-022-30695-9

Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods, 18*, 203–211. https://doi.org/10.1038/s41592-020-01008-z

Ismail, Z., et al. (2017). Normative data for hippocampal volumetry. *[full citation as originally sourced]*

Honeycutt, N. A., & Smith, C. D. (1995). Hippocampal volume measurements. *[full citation as originally sourced]*

McHugh, T. L., Saykin, A. J., Wishart, H. A., Flashman, L. A., Cleavinger, H. B., Rabin, L. A., Mamourian, A. C., & Shen, L. (2007). Hippocampal volume and shape analysis in an older adult population. *The Clinical Neuropsychologist, 21*(1), 130–145. https://doi.org/10.1080/13854040601064534

Prabhu, P., Karunakar, A. K., Sinha, S., et al. (2021). Content-based estimation of brain MRI tilt in three orthogonal directions. *Journal of Digital Imaging, 34*, 760–771. https://doi.org/10.1007/s10278-020-00400-7

Simpson, A. L., Antonelli, M., Bakas, S., Bilello, M., Farahani, K., van Ginneken, B., Kopp-Schneider, A., Landman, B. A., Litjens, G., Menze, B., Ronneberger, O., Summers, R. M., Bilic, P., Christ, P. F., Do, R. K. G., Gollub, M., Golia-Pernicka, J., Heckers, S. H., Jarnagin, W. R., McHugo, M. K., Napel, S., Vorontsov, E., Maier-Hein, L., & Cardoso, M. J. (2019). A large annotated medical image dataset for the development and evaluation of segmentation algorithms. *arXiv*. https://arxiv.org/abs/1902.09063

van Erp, T. G., Hibar, D. P., Rasmussen, J. M., Glahn, D. C., Pearlson, G. D., Andreassen, O. A., Agartz, I., Westlye, L. T., Haukvik, U. K., Dale, A. M., Melle, I., Hartberg, C. B., Gruber, O., Kraemer, B., Zilles, D., Donohoe, G., Kelly, S., McDonald, C., Morris, D. W., Cannon, D. M., … Turner, J. A. (2016). Subcortical brain volume abnormalities in 2028 individuals with schizophrenia and 2540 healthy controls via the ENIGMA consortium. *Molecular Psychiatry, 21*(4), 547–553. https://doi.org/10.1038/mp.2015.63

## Raw Results

Full statistical output: [Raw Results Doc](https://docs.google.com/document/d/19h24Ai11BXKRGk1ocDeN_5H4nn88Tl6iXJ1sZWMD5N8/edit?tab=t.0)
