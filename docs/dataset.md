# Dataset

## Target

One species: **suppilovahvero** (*Craterellus tubaeformis*) on the forest floor.
A photo is positive if at least one suppilovahvero is visible. Everything else is negative.
How the boxes were drawn is in [labelling.md](labelling.md).

## Collection

- **Where:** Mälikkälä forest in Turku (an area of about 130 × 400 m)
- **When:** the morning of 25 October 2026 (10:28 to 11:54)
- **Cameras:** two iPhones (iPhone 14 and iPhone 11) at full resolution
- **What:** mushrooms from close and far, alone and in clusters, half hidden under moss and needles, in sun and shade.
  Empty photos show the same forest floor with moss, needles, leaves, cones and bark, which look a lot like the mushroom
- **Also:** 4 GoPro HERO7 clips from the same walk and 2 indoor drone clips from 27 October. They are for the demo only and not labelled

## Counts

| | mushroom | empty | total |
|---|---|---|---|
| phone photos | 349 | 48 | 397 |
| drone photos (indoor, not used) | 0 | 2 | 2 |

We found far more mushrooms than empty spots worth photographing so the data is unbalanced. We handled it with class weights, balanced accuracy as the main score
and crops with 2 empty crops per mushroom crop (see [cnn.md](cnn.md)).
Counts per split are in [split.md](split.md).

## Processing

The pipeline turns the originals into `clean/` in R2 with the same names for everyone (`YYYYMMDD_HHMMSS_source.jpg`).
HEIC photos become JPG at quality 95 at full resolution and are turned upright.
`catalog.csv` lists every file with its time, GPS and label.

## Ethics

Only forest floor. No people or personal information in any photo or video.

## License

Photos, videos and labels are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the Craterellus team and link to the repo.
