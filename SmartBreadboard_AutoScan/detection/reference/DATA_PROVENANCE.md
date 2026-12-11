# Photographic starter source and limitations

The optional Reference Starter is an experimental image-similarity library, not a
calibrated XIAO detector. It consists of 31 approximate photographic component-body
silhouettes from the existing project's ElectroCom61 atlas (CC BY 4.0).
The original dataset landing page is https://data.mendeley.com/datasets/6scy6h8sjz/2.
Each modified crop retains its attribution and original source details in
`sprites/manifest.json`. The atlas image and benchmark JSON are provided for
inspection. Some crops include remnant leads/background. They are not 31 distinct
physical XIAO training specimens and are not evidence of in-domain accuracy.

Previous leave-original-photo-out nearest-image comparison: 15/31 correct (48.4%).
This is why these matches are shown only as unvalidated alternatives and never
accepted as component labels. The main V8 app instead loads the bundled supervised neural model by default. This small reference starter is retained for comparison and optional learning only. User-supplied internet breadboard photos are not redistributed.
