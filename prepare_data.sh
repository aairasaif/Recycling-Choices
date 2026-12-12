#!/usr/bin/env bash
# Builds data/ and data_extra_organic/ from two public datasets (about 1 GB of downloads).
#   Paper, plastic, metal: TrashNet (real photos of waste)   https://github.com/garythung/trashnet
#   Organic: Fruits-360 (fruit and vegetable photos)         https://github.com/Horea94/Fruit-Images-Dataset
# Replace or add to these with photos you take at school. That is the best upgrade there is.
set -e
mkdir -p raw && cd raw
git clone --depth 1 https://github.com/garythung/trashnet
unzip -q -o trashnet/data/dataset-resized.zip
git clone --depth 1 --filter=blob:none --sparse https://github.com/Horea94/Fruit-Images-Dataset fruits
cd fruits
git sparse-checkout set \
  "Training/Apple Red 1" "Training/Apple Granny Smith" "Training/Banana" "Training/Orange" \
  "Training/Lemon" "Training/Pear Williams" "Training/Peach" "Training/Potato Red" \
  "Training/Potato White" "Training/Tomato 1" "Training/Pepper Green" "Training/Pepper Red" \
  "Training/Strawberry" "Training/Kiwi" "Training/Plum" "Training/Corn" \
  "Training/Eggplant" "Training/Grape Blue" "Training/Beetroot" "Training/Cherry Wax Black" \
  "Training/Mulberry" "Training/Corn Husk" "Training/Banana Lady Finger" "Training/Pepino"
cd ../..

mkdir -p data/paper data/plastic data/metal data/organic data_extra_organic
cp raw/dataset-resized/paper/*.jpg   data/paper/
cp raw/dataset-resized/plastic/*.jpg data/plastic/
cp raw/dataset-resized/metal/*.jpg   data/metal/

main="apple_red_1 apple_granny_smith banana orange lemon pear_williams peach potato_red potato_white tomato_1 pepper_green pepper_red strawberry kiwi plum corn"
extra="eggplant grape_blue beetroot cherry_wax_black mulberry corn_husk banana_lady_finger pepino"
for dir in raw/fruits/Training/*/; do
  name=$(basename "$dir" | tr ' ' '_' | tr 'A-Z' 'a-z')
  if [[ " $main " == *" $name "* ]]; then dest="data/organic/$name"
  elif [[ " $extra " == *" $name "* ]]; then dest="data_extra_organic/$name"
  else continue; fi
  mkdir -p "$dest" && cp "$dir"*.jpg "$dest/"
done
echo "Done. Next: python run_experiment.py"
