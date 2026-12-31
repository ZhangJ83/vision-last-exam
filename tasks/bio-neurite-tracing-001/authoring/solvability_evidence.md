# Tracing one cortical process

## Solvability Reason

At the seed, follow the membrane surrounding the small oval to a horizontal neck that is visible in s_02 and s_03. The neck links the seed-side lobe to the profile on the right, so both belong to the same structure even when they appear separate in later sections. The larger left lobe ends on s_17, while the right profile continues between dark membranes and shrinks to a single oval just above a dark stroke in s_23. Each transition retains at least 58.16% of the smaller profile, and choosing an interior point avoids having to resolve every boundary pixel.

## Source and independent check

[SNEMI3D training volume](https://doi.org/10.5281/zenodo.7142003), CC BY 4.0, local neurite ID **9** in `seg/train-labels.tif`, zero-based sections 31 through 54. The [challenge organizers](https://snemi3d.grand-challenge.org/snemi3d/) credit Daniel R. Berger with manual delineation. This is a local 3D label in mouse cortex. The release does not document a second independent proofreader or a whole-cell identity outside the volume. The definitive grading boundary is the published annotation. The raw images alone cannot certify every boundary pixel.

## Reading the evidence

![The same window on all 24 sections](evidence_crops.png)

Each tile shows the same 340 × 100 window enlarged 2×. The header reports the position of the gold marker in the full image grid. The teal contour covers the complete local label, including both lobes. The gold points highlight the route through the neck. They are visual guides and need not themselves be adjacent voxels. The tip on the right is visible as a separate profile in s_01. In each of s_02 and s_03 you can follow both sides of the narrow connection from one lobe to the other. These sections share 2,852 labeled pixels. Their grayscale images are unusually similar (whole-crop Pearson correlation 0.9161). Both are direct crops of distinct consecutive TIFF planes 33 and 34. Treat them as closely related views of the connection. The provided data establish their order in the release, without establishing that they were independently acquired. All 495 overlapping pixels of the right lobe at the next step belong to this same connected profile. From s_04 through s_17 the lobes appear separately. The profile on the right shares 433 pixels with s_18, the first section after the left lobe ends. The last two sections share 171 pixels.

The [per-section measurements](trace.json) record 204–220 nonzero labels per crop and a centroid drift of 188.82 px. The 24 full masks form one 6-connected component and one 26-connected component. Starting from the supplied anchor, a flood restricted to the interior of each profile reaches the reference pixel on s_23 using only horizontal, vertical and forward section steps. This remains true after removing every pixel within 3.5 pixels of background on each plane. There is only one profile in the first and last sections.

The full label shares at least 70.40% of the smaller area across each adjacent pair. For a stricter check, take the anchored component on s_00 and s_01, the connected profile in s_02 and s_03 and the rightmost component thereafter. The corresponding intersections retain at least 58.16% of the smaller profile, at least 157 pixels and an inscribed disk of radius 6 pixels on every step. The fields prefixed with `full_` refer to the entire label. The unprefixed overlap fields describe the selected route. The last mask contains 269 of 984,064 pixels (0.02734% under uniform random guessing). The verifier tests membership directly, with no dilation or centroid tolerance.

## Reproduction and limitations

Run `python authoring/build.py /path/to/snemi.zip /path/to/fresh-output` with NumPy, SciPy and Pillow. Compare decoded pixels, the final mask and trace measurements. PNG compression and fonts may differ across versions. The TIFF and distributed file hashes are in [provenance.json](provenance.json). The subject was chosen for morphology, overlap, displacement and a narrow terminus. The raw EM intensities, including section-to-section exposure changes, are unmodified.

This D03 micro-perception task couples 24 observations of one object. No individual frame identifies the endpoint by itself. The reference solution uses the visible orientation of the neck and the fact that only its right end persists. It scores contrast across opposing walls in four directions, then uses dynamic programming with stack-specific movement and profile widths to find an interior pixel. These choices were made with access to the labels during development. The solver reads only the input pixels and the supplied anchor at run time. Its intermediate states estimate candidate locations and are not evaluated segmentations.

Run `python -B authoring/cv_baselines_fail.py` with OpenCV, Pillow, SciPy and NumPy for the [six baseline probes](baseline_results.json). A threshold flood can terminate before the final section. That case is recorded as no prediction. The additional relaxed flood lowers the threshold by 24 levels and retries from a disk of radius eight when the single seed stalls. Failure of these implementations cannot rule out other algorithms or establish a human performance ceiling.

## Selection history

Astra solved labels 198, 158, 249, 156, 56, 233, 268, 362, 227, 13, 146, 108, 167 and 237. An additional trial on label 356 was withdrawn before a model submission when the fixed local NCC baseline succeeded. Label 9 requires recognizing how two apparently separate profiles connect within the volume. Tracking the largest profile independently in each section would follow the lobe that terminates early. The [run record](frontier_test.json) includes the earlier results. The candidate selection was adaptive. These results cannot estimate a population failure rate or establish performance against independent human experts.
