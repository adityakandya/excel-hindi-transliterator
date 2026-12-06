# Model attribution

The transliteration model used by this project is:

- **Model:** IB-Emper/hindi-translit-v3
- **Model repository:** https://huggingface.co/IB-Emper/hindi-translit-v3
- **Declared license:** MIT
- **Model-card evaluation:** 62.5% top-1 and 77.0% top-3 on the Dakshina Hindi test set under the model card's beam-search/LM-rescoring setup; this is not a guarantee for proper names or for the app's simpler decoder.
- **Included code:** `model.py` adapts the repository's model architecture and checkpoint loader for local CPU inference.
- **Weights:** `best.pt` are downloaded at runtime from the model repository; they are not included in this project ZIP.

Please consult the model repository and its license before redistributing or using this project commercially.
