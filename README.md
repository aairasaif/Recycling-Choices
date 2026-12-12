# Recycling sorter (Python + OpenCV)

Classifies a photo or live camera view as **paper, plastic, metal or organic** and tells you which bin it goes in.
OpenCV turns each image into numbers (colour, texture, shape, shininess). A scikit-learn SVM learns from them.

## Run it

    pip install -r requirements.txt
    ./prepare_data.sh                 # downloads the two public datasets into data/
    python run_experiment.py          # the train, test, find confusions, add data, retest study
    python run_variety_topup.py       # new kinds of items versus more of the same
    python train_final.py             # builds models/sorter.joblib from everything
    python predict.py --camera 0      # hold an item in the box, press q to quit
    python predict.py --image bottle.jpg

Edit the `BINS` table at the top of `predict.py` to match your school's bins. If confidence is under 50%
the sorter says "not sure, ask a teacher" instead of guessing.

## How the test is kept honest

* Test images are never used for training. Each test set has 100 images per category (400 total).
* Organic test items are whole fruit and vegetable types the model never saw (for example plum, corn),
  because Fruits-360 is a rotation series of the same object and a random split would leak.
* Every number is the average of 10 random splits, because one split of 400 images is noisy.
* The backdrop is masked out by default. A check that shows the model only the photo's outer frame still
  scores 69% (guessing is 25%), so background colour is a real shortcut in this data. Results with and
  without masking are in `results/`.

## Results (average of 10 splits, backdrop removed)

| Training set | paper | plastic | metal | organic | overall |
|---|---|---|---|---|---|
| 1. Baseline, 40 images per class | 67% | 60% | 68% | 63% | 64.4% |
| 2. + 240 images for the two classes in the top confusion | 52% | 49% | 81% | 63% | 61.0% |
| 3. + 240 images for the class most often missed | 61% | 64% | 58% | 62% | 61.1% |
| 4. + 240 images spread evenly | 73% | 67% | 76% | 68% | 70.9% |
| 5. All available data (reference) | 87% | 76% | 76% | 72% | 77.4% |

Overall standard deviation across splits is about 5 points. Organic varies most (about 16 points) because it
depends on which four fruit types were held out.

### What it confuses

* Most common top confusion: **organic mistaken for metal** (6 of 10 splits).
* By item, from the first split: plum 0% correct (read as metal, dark and shiny), corn 24% (read as paper
  or metal, pale yellow), strawberry 88%, white potato 100%. `results/mistakes_before.jpg` shows the actual items.
* Among the real waste photos, shiny cans, foil and clear plastic are swapped with each other, and thin white
  plastic is read as paper.

### What adding data did

* Piling images onto the confused classes made things worse (-3 points). It unbalanced the training set and
  pushed other items toward "metal".
* The same number of images spread evenly improved overall accuracy in 10 of 10 splits (+6.5 points).
* More images of fruit types the model already knows did nothing for plum or corn. Adding **new kinds** of
  organic items (eggplant, blue grape, beetroot, mulberry, black cherry, corn husk, lady finger banana, pepino)
  took plum from 0% to 80%, corn from 25% to 68% and organic from 68% to 88%, with metal giving up 3 points.

| Test (10 splits) | paper | plastic | metal | organic | overall | plum | corn |
|---|---|---|---|---|---|---|---|
| A. 100 per class | 73% | 67% | 76% | 68% | 71% | 0% | 25% |
| B. A + 120 more of known kinds | 73% | 67% | 76% | 72% | 72% | 0% | 25% |
| C. A + 120 new kinds | 73% | 66% | 73% | 88% | 75% | 80% | 68% |

The lesson for a school collection drive: collect a wide variety of items, not hundreds of the same bottle.

## Limits to know about

* The organic photos are studio shots of whole fruit on white, not messy food scraps, and come from a different
  source than the other three classes. Organic accuracy here is probably optimistic for real compost.
* TrashNet has no item IDs, so the same object photographed twice could land in both train and test.
  This may inflate paper, plastic and metal slightly.
* Hand-built features top out near 77% on this data. Photographing your own school's items, in your own bins and
  lighting, is the biggest upgrade. After that, a small neural network (transfer learning) is the next step.
* Glass, cardboard and general trash are not covered. TrashNet includes photos for all three if you want to extend.
