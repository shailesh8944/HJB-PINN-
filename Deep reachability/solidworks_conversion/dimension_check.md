# Dimension check for the four supplied STEP files

All measurements below are in **millimeters**. The STEP files declare millimeter units. The dimensions are measured from their solid geometry, not inferred from their filenames. Values marked “about” reflect the faceted approximation of curves.

| Part | Overall X × Y × Z | Geometry |
| --- | ---: | --- |
| Bottom hemisphere | 140 × 140 × 60 | One solid, 13,945 planar faces |
| Top hemisphere, no port | 140 × 140 × 71 | One solid, 13,257 planar faces |
| Main deck | 106 × 106 × 13.5 | One solid, 1,435 planar faces |
| Battery cradle | 47 × 44.5 × 9.2 | One solid, 312 planar faces |

## Fit observations

- **Shell outside diameter:** Both hemispheres measure 140 mm across X and Y, so their outer flange envelopes match.
- **Shell bolt pattern:** Each flange has six concentric hole positions at 60-degree spacing on an approximately 130.6 mm pitch circle (65.3 mm center radius). The hole axes line up in the supplied coordinates.
- **Shell hole sizes:** The bottom holes measure about 5.6 mm diameter; the top holes measure about 4.4 mm diameter. Confirm that this difference is intentional for the chosen fastener or insert.
- **Main deck envelope:** Its main 106 mm diameter corresponds to 53 mm radius. Its largest measured radial extent is about 53.34 mm. The shell opening has points at about 56.79 mm radius at the flange plane, giving roughly 3.45 mm radial envelope margin if the deck is centered at that plane. This is an envelope check, not a full interference check.
- **Battery cradle envelope:** The cradle's 47 × 44.5 mm footprint lies within the deck's 106 mm diameter envelope when centered. Mounting locations and interference with deck details remain unverified.

## Important limits

All four STEP files contain planar facets rather than analytic cylinders and spherical surfaces. Saving them as `.SLDPRT` retains editable solid bodies so you can add cuts, bosses, and other features in SOLIDWORKS, but does **not** recreate the original sketches or feature dimensions. A clean parametric model requires the original CAD files or a remodel based on a dimensioned drawing.

The files do not specify assembly mates, intended orientation, fasteners, or tolerances. Therefore the measurements above cannot prove that the complete assembly fits without interference.

## Make the SOLIDWORKS parts

1. Put `convert_step_to_sldprt.vbs` in the same Windows folder as all four original `.step` files.
2. Close any open copies of these STEP files in SOLIDWORKS, then double-click the script on a Windows computer with SOLIDWORKS installed.
3. Check the four `.SLDPRT` files and `conversion_log.txt` in the new `SolidWorks_Parts` folder.

The script does not change the original STEP files and does not overwrite existing `.SLDPRT` files. Open each result in SOLIDWORKS and check that it reports one solid body before editing.
