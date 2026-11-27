\# Dataset: how it was captured



This file describes how the images in `data/live\_calib/` were captured.



\## The inspection board

\- Material: brown cardboard, cut to 10 x 10 cm

\- 4 silver screws, one near each corner (about 2 cm in from the edges), forming a square

\- Screws pushed in by hand, flat and fully in, heads facing up

\- The silver screws contrast with the brown cardboard, which makes them easy to see



\## Camera setup

\- Camera: (OEM) 1080p HD USB webcam, 1920 x 1080

\- Mounting: webcam clipped to a fixed stand, pointing straight down at the board

\- Distance from webcam to board: about 15-20 cm

\- The board fills most of the frame and is centred, with a small gap around it

\- The camera was not moved between shots; the board was placed back in the same spot each time

\- Live preview was checked on the laptop screen before each capture

\- Lighting: 3 smartphone flashlights



\## Images

All images are stored in `data/live\_calib/` and named `<class>\_<number>.jpg`.

For missing screws, the name also says which screw was removed:

TL = top-left, TR = top-right, BL = bottom-left, BR = bottom-right.



| Class           | Images | How it was made |

|-----------------|--------|-----------------|

| `good`          | 8      | All 4 screws in, clean board |

| `missing\_screw` | 7      | One screw removed, hole left visible (BL: 2, BR: 2, TL: 1, TR: 2) |



Total: 15 images. Each missing\_screw image has exactly one screw removed.



\## Notes

\- The same distance and zoom were used for every image

\- Date captured: 12 November 2026

