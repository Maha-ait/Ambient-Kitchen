# Sources for the expanded candidate dataset

These sources are candidate data. Presence here does not mean the source was
used to train a deployed model. Per-image provenance records the exact input,
label, source URL, author, license, hash and review status.

- **BanglaVeg**, Md Jobayer Ahmed, Ratu Saha, Arpon Kishore Dutta and Mayen Uddin
  Mojumdar. Mendeley Data V4, [10.17632/b9rvg4f2st.4](https://doi.org/10.17632/b9rvg4f2st.4).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The generic Bean class is not mapped to French beans. Red onion mapping comes
  from the previously visually checked Onion class.
- **FruitNet**, Kailas Patil and Vishal Meshram. Mendeley Data V2,
  [10.17632/b6fftwbr2v.2](https://doi.org/10.17632/b6fftwbr2v.2).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Apple, banana, guava, lime, orange and pomegranate are mapped to their grocery
  identities, across quality folders. The app does not grade freshness.
- **AMCD**, Ahsan Karim, MD TANJUM AN TASHRIF, Mahir Shahariar Hossain,
  Md Kowsar Ahmed, MD Tufayel Haque Raha and Umme Sara. Mendeley Data V2,
  [10.17632/7rv9wg3ksd.2](https://doi.org/10.17632/7rv9wg3ksd.2).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Downloaded examples include repeated and pre-augmented views. Some class
  assignments need checking. All AMCD images are held for visual review.
  Taro leaves and mustard seed classes are excluded from root/leaf mappings.
- **Nature's Best vs. Bruised: A Veggie Evaluation**, Bidisha Samanta,
  Sriparna Banerjee, Ranadhir Das, Sheli Sinha Chaudhuri and Khalifa Djemal.
  Mendeley Data V2, [10.17632/b2mvj3kjfx.2](https://doi.org/10.17632/b2mvj3kjfx.2).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  A reviewed sample of 117 raw taro corm photos was selected from 40 separate
  capture groups. The groups are retained in provenance so related views stay
  together during train/validation/test splitting. Leaf and stem photos are not
  mapped to taro root.
- **Fruit Detection and Multi-Variety Classification System**, Abishek Abi.
  Mendeley Data V1, [10.17632/d7t99ykjkx.1](https://doi.org/10.17632/d7t99ykjkx.1).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  A reviewable sample was selected evenly from black, green and red grape
  folders. One clear raisins photo was rejected; retained photos show grapes.
  The archive has third-party stock imagery and visible marks in some photos, so
  source license declarations and any embedded third-party credits remain in
  each image's provenance for review before redistribution.
- **Indian Medicinal Leaves Image Datasets (DIMPSAR)**, Pushpa B R and Shobha
  Rani. Mendeley Data V3, [10.17632/748f8jkphb.3](https://doi.org/10.17632/748f8jkphb.3).
  Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  A Hugging Face mirror supplies 79 rows from its exact `Malabar_Spinach`
  label. These are single-leaf images; no Pea, Taro, Drumstick, or other leaf
  labels are mapped to edible pods, corms, or fruits. The accepted leaves are
  visually correct but still require capture-group checks in the split gate.
- **Wikimedia Commons**: exact file pages and photographer attribution appear
  in `provenance.jsonl`. Only declared CC BY, CC BY-SA, CC0 or public-domain
  photographs are considered. Resizing is the recorded derivative operation.
  CC BY-SA derivatives remain available under the source's stated version.
  Search results are not automatically accepted as training labels. Collection
  stops when the service returns a rate-limit response.
- **iNaturalist**: only photographs explicitly licensed `cc0`, `cc-by` or
  `cc-by-sa` are collected. Attribution, observation URL, photo ID, taxon ID
  and review status are retained per image. Species identity/fruiting or leaf
  annotations do not prove that the correct edible part appears in the selected
  photo; every candidate requires visual review. API metadata requests are
  limited to at most one per second. See the
  [official API practices](https://www.inaturalist.org/pages/api+recommended+practices).
- **Open Images**: the previous public non-food collection is retained as a
  rejection class, with human box annotations and original Flickr attribution.
  Photographs in that collection are explicitly listed as
  [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); annotations are CC BY 4.0.
  See [official downloads and license information](https://storage.googleapis.com/openimages/web/download_v7.html).

No images with missing or unapproved licenses are accepted by the collectors.
Declared dataset licenses do not resolve possible third-party labeling or image
issues; questionable examples remain outside training until reviewed.

The backbone is TensorFlow's
[EfficientNet-Lite0 FP32 version 2](https://www.kaggle.com/models/tensorflow/efficientnet/tfLite/lite0-fp32/2),
Apache-2.0. Source architecture:
[TensorFlow EfficientNet-Lite](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet/lite).
The vendored metadata schema comes from MediaPipe 0.10.14 under Apache-2.0;
its source note and license are included in `vendor/`.
