# Two links in a Roman die chain

## Solvability Reason

The surviving details retain the spacing of the eye, hair and nose on one side and the angles of two hind legs on the other. A rotation, scale and translation per comparison register each impression, after which locally normalized relief and edge directions can be compared on the common interior. The strongest matches score 1.16445 versus 1.00610 on the obverse and 1.35718 versus 1.17960 on the reverse. Each query die occurs on precisely one other object in the independent RRDP records, so both answers are discrete and require no tolerance.

## Catalogue evidence

The [CRRO type record](https://numismatics.org/crro/id/rrc-361.1c) attributes RRC 361/1c to P. Crepusius, Rome, 82 BCE. All 41 are silver denarii of that single subtype. The laureate head may be Apollo. The reverse shows a rider with a spear over P·CREPVSI. Control letters, symbols and numerals vary within the issue. The standardized detail windows omit the identifying combination of field marks on the query. They preserve differences in physical placement of the strike. Some candidates retain portions of the legend or field. None bears a specimen label, museum scale or accession number.

| Specimen | Museum ID | RRDP row | Obverse ID suffix | Reverse ID suffix |
| --- | --- | --- | --- | --- |
| q | DNB RO-00801 | 0271dc7e | 1c.o.205 | 1.r.218 |
| c34 | [ANS 2002.46.262](https://numismatics.org/collection/2002.46.262) | 06b680a3 | 1c.o.205 | 1.r.236 |
| c28 | [ANS 1981.165.2](https://numismatics.org/collection/1981.165.2) | 5962ad59 | 1c.o.202 | 1.r.218 |
| c31 | [ANS 1944.100.557](https://numismatics.org/collection/1944.100.557) | 477748b3 | 1c.o.336 | 1.r.387 |

Prepend `rrc-361.` to these suffixes. The [obverse](https://numismatics.org/rrdp/id/rrc-361.1c.o.205) is labelled Crescent I and the [reverse](https://numismatics.org/rrdp/id/rrc-361.1.r.218) is labelled 239. The misleading [reverse of c31](https://numismatics.org/rrdp/id/rrc-361.1.r.387) is labelled 369. The human-readable numbers can differ from the permanent URI numbers.

The [American Numismatic Society's RRDP](https://numismatics.org/rrdp/) publishes Richard Schaefer's attributions. Match the 41 canonical URIs in [provenance.json](provenance.json) to the specimen CSV, check the type column, then compare the two die columns separately. All rows credit rschaefer. Every assignment was cross-checked against the corresponding RRDP page and the named graph at [Nomisma](https://nomisma.org/query). These are three views of the same catalogue. They are independent of the image solver. The record establishes scholarly attribution from strikes. It does not establish review of each individual assignment, the identity of the engraver, or a shared physical crack.

The candidates have 40 distinct dies per face. Including the query, the multiplicities on each side are 39 singletons and one doubleton. The two repeated dies involve different candidates. Uniform random guessing without replacement succeeds with probability 1/1560, approximately 0.0641%.

## Inspection and registration

![Query, matching strike and closest competing die for each face](evidence_crops.png)

On the obverse look at the two narrow curls hanging below the large hooked lock. With the lower eyelid and nose registered, the curls terminate lower and closer together in the query and c34 than in c18. The query has softer relief and the ANS coin has a conspicuous dark shadow beside the eye. On the reverse, the horse appears upside down in query coordinates. Follow the bend of each hind leg, especially the wedge between them and the short return under the hock. The worn query loses the sharp bright rims seen on c28. The two leg contours of c31 appear close over a larger area, but differ in their relative bends and in the width of the narrow gap. The circles guide inspection and do not supply coordinates to the solver. Black indicates absent support.

The solver scans the full angle range and six scales at 64 pixels, optimizing translation by correlation. It refines poses on a 96-pixel grid. Local patch peaks with subpixel interpolation supply a RANSAC similarity proposal, retained only when the overlap score improves. For each pose it sums cosine similarities of four channels over the overlap. These channels are normalized bandpass intensity, local edge strength, and two double-angle components of edge direction. The double angle gives equal orientation to edges with opposite polarities. No free local deformation is allowed. Scores are similarities, not probabilities. [rankings.json](rankings.json) records every score and the pose as degrees counterclockwise, scale, x and y translation in the 96-pixel frame. Rotating the query separately by 90, 180 and 270 degrees retained both winners.

## Selection and controls

The ground truth came from the catalogue before image scoring. The task is deliberately selected for difficulty. Development included larger reverse windows and alternative distractors. A wider window emphasized common lettering and favored another museum photograph. One preliminary distractor that outranked the true link during development was replaced with a different eligible, worn ANS strike before blind testing. The fixed reverse window focuses on the hind legs. All objects use the same fractional crop rules. The reported margins measure the chosen task and do not estimate accuracy on new issues.

| Image-only control | Obverse pick | Reverse pick | Reward |
| --- | --- | --- | --- |
| SIFT + RANSAC | c06 | c04 | 0 |
| ORB + RANSAC | c07 | c26 | 0 |
| Polar rotation NCC | c03 | c17 | 0 |
| Masked polar Sobel NCC | c17 | c39 | 0 |
| Global intensity registration | c34 | c31 | 0 |
| Blind agent | c34 | c31 | 0 |

The two feature extractors test one family. The three requested families all fail. Ties use ascending specimen ID. See [baseline_results.json](baseline_results.json), [registration_results.json](registration_results.json) and [frontier_test.json](frontier_test.json). The blind agent explicitly compared c28 and c31. It favored the broader agreement of the hocks and ground line in c31. The incorrect reverse is a visual identification error. There was one run and no change to the graded assets or instruction.

## Reproduction

Run `python authoring/audit.py` from the task folder. Supplying a flat directory of the original JPEGs as the optional argument also checks raw hashes and recreates the pixels using OpenCV 4.10.0. Run `python authoring/cv_baselines_fail.py`, `python authoring/global_registration.py` and `python authoring/evidence.py` to regenerate the controls and plate. The reference solver reads only the supplied PNGs. Its input path defaults to `/workspace/assets` and can be changed using `VLE_WORKSPACE_DIR` for local evaluation.

