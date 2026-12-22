# Egyptian Coin Counter & Sorter (catalog #4, Tier 1)

Counts the Egyptian coins in one overhead photo, sorts them by denomination, and adds up their value. A printed ArUco marker of known size in the frame sets the scale, so pixels become millimetres whatever the camera height.

![example](assets/example.jpg)

**Result (30 rendered test photos, camera height varied):** every coin was found, with no misses and no false circles. Size alone sorted 99.2% of coins, and the total was exact in 28 of 30 photos. Adding the colour check (the stretch goal) reached **100%, with 30 of 30 totals exact**.

| Method | Denomination accuracy | Missed | False alarms | Exact total |
|---|---|---|---|---|
| Size only | 99.2% | 0 | 0 | 28/30 |
| Size + colour check | **100%** | 0 | 0 | **30/30** |

## How it works

| Coin (current issue) | Diameter | Look |
|---|---|---|
| 25 PT | 21 mm | silver-grey (nickel-plated steel) |
| 50 PT | 23 mm | brass |
| 1 EGP | 25 mm | bimetallic: silver centre, golden ring |

1. **Scale:** detect the ArUco marker, then mm per pixel = marker size ÷ mean side length in pixels.
2. **Coins:** grey + Gaussian blur, then `HoughCircles`, with the radius range set in millimetres (17–29 mm). The marker is masked out first.
3. **Radius refinement:** Hough radii come in whole pixels, which is too coarse when coins differ by 2 mm. Along 32 rays from each centre, the strongest edge gives a sub-pixel radius.
4. **Denomination:** the nearest diameter. **Colour check (stretch goal):** HSV saturation of the centre vs. an outer ring separates silver, brass and bimetal. Between the two closest sizes, the one whose colour agrees wins.
5. **Total value:** the sum of the denominations.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py marker                          # data/marker.png - print it, measure the black square
python main.py count my_coins.jpg --marker-mm 40   # -> outputs/counted.jpg + JSON
python main.py evaluate                        # the table above
```

**Taking your own photo:** shoot from directly above, with the coins and the printed marker on a plain, non-shiny background and no coins touching.

The test photos are rendered by `coins/synth.py`, with true sizes and colours, uneven light, noise and shadows. So the numbers above measure the pipeline against a known answer. Real photos, with glare and worn coins, will be harder, and `--size-only` shows how much the colour check adds there.

Coin diameters from [Numista](https://en.numista.com/13799) and [ucoin.net](https://en.ucoin.net/catalog/?country=egypt).

## What I learned
Two millimetres separate each denomination, so the measurement chain matters more than the detector. That means a reference object for scale and sub-pixel radius refinement, because Hough's whole-pixel radii were too coarse. Size alone was nearly enough, but a cheap colour cue fixed the last borderline coins, which is the general lesson: add a second independent feature where the first one is ambiguous.

Python · OpenCV (ArUco, Hough) · NumPy. CSE381 Computer Vision, MSA University.
