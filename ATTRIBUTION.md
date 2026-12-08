# Attribution and third-party material

The code and documentation in this repository are MIT-licensed (see `LICENSE`). The items below are **not** relicensed
under MIT; they keep their own terms.

## Training data (not redistributed here)
Raw data is never committed; `scripts/fetch_data.sh` fetches the free sources. Licences as recorded in
`docs/03-dataset.md`:

| Source | Licence |
|---|---|
| Noto Emoji (Google) | images Apache-2.0 |
| Twemoji (jdecked fork; original creators: Twitter, Inc. and contributors) | graphics CC-BY 4.0 |
| Fluent Emoji (Microsoft) | MIT |
| OpenMoji | CC BY-SA 4.0 |
| Unicode CLDR annotations | Unicode License v3 |
| PixelGPT 24×24, free 20K edition (unstonio) | CC BY 4.0 per its Hugging Face card (the bundled LICENSE.txt is an unfilled placeholder) |
| PixelGPT full edition (unstonio, itch.io, paid) | commercial licence: ML training and use of trained models allowed; the dataset may not be redistributed |

## Model weights and generated sprites
Weights committed under `artifacts/` and sprites shown in `docs/`, the slides and the bank site come from models trained
on the data above. They are shared for research and teaching, with the attribution above. Some early models (the v32
line) were trained on data that includes OpenMoji (CC BY-SA 4.0) and Twemoji (CC-BY 4.0); if you reuse those weights,
follow those licences' attribution and share-alike terms.

## Tools
- HyperFormula (GPL-3.0) is used only as a local test oracle (`src/spritesheet/oracles/`, installed under `tools/`); it is
  not included in this repository or in the generated workbooks.
- OpenAI CLIP (MIT) word vectors feed the model's word table.
