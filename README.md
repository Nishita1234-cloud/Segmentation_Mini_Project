# Segmentation_Mini_Project
Mini Project segmenting hippocampus for my own learning of segmentation models

Hippocampus Segmentation Project

Goal + Introduction

This mini-project is to get myself familiar with tuning hyperparameters in segmentation models. Based on my understanding one of the most important factors to tune is augmentation parameters, as this can help the model still be able to predict the region of interest from scans with slight variation from the original training data. I split the augmentation experiments into three different categories (none, light (only geometric), heavy (geometric + noise and intensity variation). In this project I choose a Unet to segment the anterior and posterior hippocampus accurately. The parameters I choose for each transform are either supported by research or widely utilized in segmentation models that performed the best on hippocampus data (nnUnet). 

Methods 

For this project I have used the Medical Segmentation Decathlon hippocampus data. According to the MSD website the hippocampus data has 394 MRI images with 263 training images and 131 testing images. The goal of the task is to segment the anterior and posterior hippocampus with high accuracy. The leading model in this task is nnUnet. According to their documentation (Antonelli et al., 2022; Simpson et al., 2019) there are individuals with non-affective psychotic disorders (i.e., schizophrenia, schizoaffective disorder, schizophreniform disorder). All the data was collected by Vanderbilt University. All participants had no history of significant medical or neurological conditions, head trauma, or current substance use or dependence. Scans were acquired using a Philips Achieva scanner with a 3D T1-weighted MPRAGE protocol (TI/TR/TE = 860/8.0/3.7 ms), producing 170 sagittal slices at 1.0 mm³ voxel resolution (Simpson et al., 2019). 

Augmentations used in this mini-project are listed below. *Note: I do acknowledge that I have not used all of the augmentation types listed in nnUnet’s documentation. This project is mainly for me to start understanding different types of augmentation and how they are applied, so although I understood the other augmentations I wanted to keep the augmentations relatively simple. 

Flip
The brain (including the hippocampus) is split into the right and left hemispheres. The morphology of the left and right hippocampus are similar, making a left-right mirror flip representing anatomical symmetry. I chose to do a random flip across the left-right axis with a 0.5 probability. This is slightly different from nnUnet’s own design where it gives 0.5 probability of flipping across all each axis. 

Rotation
Prabhu et al. (2021)  measure real uncorrected brain MRI tilt across three orthogonal directions and found mean tilt angles of 6.2° ± 3.94° (X-axis, pitch), 2.35° ± 2.61° (Z-axis, yaw), and 5° ± 4.36° (Y-axis, roll). Covering roughly one standard deviation above the mean lands around 9-10° for X and Y axes and then around 5° for axes Z. To keep all axes consistent and to avoid major distortions I chose to do random rotation of U(-10,10)  degrees across all axes with a 0.2 probability. This is slightly different from the random rotation of U(-30, 30) for 3D patches with a 0.2 probability. 

Scaling
Honeycutt and Smith (1995) report normal adult hippocampal volumes of roughly 2.90 cm³ (right) and 2.78 cm³ (left), and Ismail et al. (2017) report comparable values of 2.629 ± 0.424 cm³ (~16% variation) and 2.578 ± 0.437 cm³ (~17% variation) for right and left hippocampus respectively in normal human adults in the 20-80 age range. Another study notes that the older normal adult population (age 70.6±5.1 years) specifically the volumes of the right and left hippocampus are  3.68 ± 0.42 cm³ (~11% variation) and 3.48 ± 0.43 cm³ (~12% variation; McHugh et al., 2012). Furthermore, schizophrenia patients have on average 4.10% lower hippocampus volumes compared to healthy controls (van Erp et al., 2016). Averaging with respect to right and left hippocampal volumes the variation in volume is 13.5-14.5%. Hence I chose the average of ~15% variation from healthy adults with the lower limit ~4% lower as the random scale U(0.81, 1.14) with a 0.2 probability. This is slightly different from nnUnet’s scaling sampled from U(0.7, 1.4) with a 0.2 probability. . 

Gaussian Noise
This dataset’s scans were acquired on a Philips Achieva which is a modern tool where structural brain MRI is usually collected with a multi-channel phased-array head coil rather than a single coil. As the number of combined channels increases, that distribution’s degrees of freedom increase with it, and it probably converges toward a Gaussian shape. It’s also worth noting that nnU-Net’s own default augmentation uses plain Gaussian noise (Isensee et al., 2021). nnUnet’s default Gaussian noise is drawn from U(0, 0.1) with a 0.15 probability, however given that there are only MRI images in this dataset all collected using the same methods I decided to decrease the noise to a U(0, 0.05 distribution instead keeping the probability the same (0.15). 

Gaussian Blur
nnU-Net triggers blur with probability 0.2 per sample, then independently with probability 0.5 per modality present in that sample. With one modality, that second draw only ever happens once, so the effective probability an eligible sample actually gets blurred is 0.2 × 0.5 = 0.1. Hence I kept the kernel width of U(0.5, 1.5) from nnU-Net’s gaussian blur default but changed the probability to 0.1 (Isensee et al., 2021). 

Gamma
Although all images were acquired using the same scanner and standardized 3D T1-weighted MPRAGE protocol, modest nonlinear intensity differences can still arise from acquisition-related factors. Gamma augmentation could simulate these intensity variations that lets the network to rely more on spatial and morphological features than exact voxel intensities. nnU-Net's default gamma range is U(0.7, 1.5) at a probability of 0.15 (Isensee et al., 2021). Since this dataset was acquired on Philips Achieva scanner with one fixed protocol, the  acquisition-driven contrast variability might be smaller than what nnU-Net’s default assumes. Hence I narrowed the range to U(0.85, 1.15), keeping the probability at 0.15. 

Model 
The model used was a standard 3D residual U-Net consisting of 5 resolution levels, starting with 16 feature channels and doubling at each level. Downsampling between adjacent levels was performed using a stride of 2, and each resolution level featured 2 residual blocks. The loss function used was Dice + Cross Entropy. 

Evaluation Metrics and Analyses

In the following analyses I wanted to see which method heavy vs light augmentation method performed the best in segmenting anterior vs posterior hippocampus. I also wanted to see within each method whether the anterior or posterior hippocampus was better segmented. I used the weights that produced the best performance on the validation set for both methods for this analysis. 

Since these cases are evaluated on the exact same validation cases, and anterior vs posterior evaluation scores come from the exact same cases, and scores are most likely skewed, I performed paired comparisons using the Wilcoxon signed-rank test. 

Dice Score: This evaluation metric measures the overall overlap between the segmentation and ground truth. 

Hausdorff Distance (HD95): This evaluation metric captures the worst-case boundary differences between the segmentations and ground truth. 

Average Surface Distance (ASD): This evaluation metric measures the overall typical boundary error across the entire segmentation compared to the ground truth mask. 
Sensitivity and Precision: Sensitivity measures how much of the actual ROI is successfully detected whereas precision is a measure of how well the model is actually detecting the ROI. High  precision means that when the model says it found the ROI, it is almost always right and rarely includes mistakes
Relative volume difference: This measures how much a volume has changed or differs from a reference value, expressed as a percentage or fraction of that reference volume. 

Results (Informally presented- Take a look at this) 
No augmentation overfits noticeably, while light and heavy both close that gap by a similar amount and land in the same place on validation performance, even though they get there by fitting the training set differently (heavy fits training data least tightly of the three, since it has the most aggressive augmentation)
Dice, HD95, and ASD showed no significant paired difference between light and heavy augmentation, for either anterior or posterior (all p > 0.45). Overlap with ground truth and boundary distance were statistically not different between the two augmentation levels.
Anterior hippocampus region sensitivity was significantly different between conditions (p = 0.0054), with light augmentation method higher than heavy augmentation method  (mean 0.870 vs. 0.860; median 0.876 vs. 0.869).
Anterior hippocampus region precision was significantly different between conditions (p = 0.0026), with heavy augmentation higher than light augmentation method mean 0.834 vs. 0.824; median 0.860 vs. 0.845).
Anterior relative volume difference (RVD) was significantly different between conditions (p = 0.0010), with light augmentation method showing larger over-segmentation than the heavy augmentation method (mean +6.32% vs. +3.92%; median +3.76% vs. +2.88%).
Posterior hippocampus precision was significantly different between conditions (p = 0.0414), with light augmentation method higher than heavy augmentation method (mean 0.832 vs. 0.826; median 0.842 vs. 0.831) 
Posterior hippocampus sensitivity and RVD showed no significant paired difference
Caveat: for posterior RVD under heavy augmentation, the mean (+3.49%) and median (−0.49%) point in opposite directions, suggesting a small number of outlier cases are pulling the mean upward while the typical case is near zero or slightly under-segmenting. This comparison wasn't significant, so it doesn't affect the conclusions above.
Anterior vs. posterior, within each augmentation level (high vs low) 
Dice, HD95, and RVD showed no significant paired difference between anterior and posterior in either light or heavy (all p > 0.19). Overall overlap and volume accuracy were comparable across regions.
ASD showed a significant paired difference in both light augmentation method (p = 0.0012) and heavy augmentation method (p = 0.0049), with anterior hippocampus worse (larger boundary distance) than posterior hippocampus (light: mean 0.649 vs. 0.569; heavy: mean 0.649 vs. 0.584)
Sensitivity showed a significant paired difference under light augmentation only (p = 0.0278), with anterior higher than posterior in most paired cases (mean 0.870 vs. 0.848). Under heavy augmentation this was not significant (p = 0.3021). 
Precision showed no significant paired difference between anterior and posterior in either condition.

Conclusion
Light and heavy augmentation had almost the same Dice, HD95, and ASD scores, which likely comes down to a couple of things. First, light augmentation and heavy augmentation share the same geometric transforms (flip, rotation, scaling). Heavy augmentation just adds a few intensity changes (noise, blur, gamma) on top, and those were kept fairly subtle on purpose since this is single-scanner, single-protocol data. So the extra augmentation in heavy may just not be different enough from light to increase accuracy in segmenting the anterior and posterior hippocampus. Second, Dice combines two ideas together: how much true tissue the model catches and how much extra tissue the model wrongly includes. So, even when those two factors shift in opposite directions (as they did here), they can cancel out and leave Dice looking unchanged. In this case the two methods do not produce models that perform identically, they could be just making different kinds of mistakes that happen to average out to the same Dice score.
The posterior hippocampus average boundary being segmented more accurately than the anterior in both methods is most likely an anatomy related rather than augmentation related, since it showed up regardless of which augmentation was used. The anterior hippocampus has a more complex, curved shape and sits right next to other brain structures, so its edges are naturally harder to pin down precisely for both the model and probably for whoever labeled the ground truth. The posterior part is thinner but shaped more simply and uniformly, which gives the model a cleaner, more consistent boundary to learn.
As for why sensitivity, precision, and relative volume accuracy differed between light and heavy in the anterior region,  the intensity augmentations in heavy (noise, blurring, contrast/gamma changes) could have made the model less reliant on small, precise intensity differences right at the tissue boundary, since those cues were less consistent during training. That would make the model a bit more cautious about labeling uncertain edge voxels as hippocampus, which shows up as slightly missing a few true voxels (lower sensitivity) but also including fewer wrong ones (higher precision for anterior hippocampus) and landing closer to the true volume (lower RVD). Light augmentation, without that intensity noise, lets the model lean more on those same fine intensity cues, so it tends to include more of the ambiguous boundary tissue, catching more of the true hippocampus but also pulling in more tissue that isn't actually there for the anterior hippocampus region. 


Citations: 

Antonelli, M., Reinke, A., Bakas, S., Farahani, K., Kopp-Schneider, A., Landman, B. A., Litjens, G., Menze, B., Ronneberger, O., Summers, R. M., van Ginneken, B., Bilello, M., Bilic, P., Christ, P. F., Do, R. K. G., Gollub, M. J., Heckers, S. H., Huisman, H., Jarnagin, W. R., McHugo, M. K., … Cardoso, M. J. (2022). The Medical Segmentation Decathlon. Nature communications, 13(1), 4128. https://doi.org/10.1038/s41467-022-30695-9

Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 18, 203–211. https://doi.org/10.1038/s41592-020-01008-z

McHugh, T. L., Saykin, A. J., Wishart, H. A., Flashman, L. A., Cleavinger, H. B., Rabin, L. A., Mamourian, A. C., & Shen, L. (2007). Hippocampal volume and shape analysis in an older adult population. The Clinical neuropsychologist, 21(1), 130–145. https://doi.org/10.1080/13854040601064534

Prabhu, P., Karunakar, A. K., Sinha, S., et al. (2021). Content-based estimation of brain MRI tilt in three orthogonal directions. Journal of Digital Imaging, 34, 760–771. https://doi.org/10.1007/s10278-020-00400-7

Simpson, A. L., Antonelli, M., Bakas, S., Bilello, M., Farahani, K., van Ginneken, B., Kopp-Schneider, A., Landman, B. A., Litjens, G., Menze, B., Ronneberger, O., Summers, R. M., Bilic, P., Christ, P. F., Do, R. K. G., Gollub, M., Golia-Pernicka, J., Heckers, S. H., Jarnagin, W. R., McHugo, M. K., Napel, S., Vorontsov, E., Maier-Hein, L., & Cardoso, M. J. (2019). A large annotated medical image dataset for the development and evaluation of segmentation algorithms. arXiv. https://arxiv.org/abs/1902.09063

van Erp, T. G., Hibar, D. P., Rasmussen, J. M., Glahn, D. C., Pearlson, G. D., Andreassen, O. A., Agartz, I., Westlye, L. T., Haukvik, U. K., Dale, A. M., Melle, I., Hartberg, C. B., Gruber, O., Kraemer, B., Zilles, D., Donohoe, G., Kelly, S., McDonald, C., Morris, D. W., Cannon, D. M., … Turner, J. A. (2016). Subcortical brain volume abnormalities in 2028 individuals with schizophrenia and 2540 healthy controls via the ENIGMA consortium. Molecular psychiatry, 21(4), 547–553. https://doi.org/10.1038/mp.2015.63




