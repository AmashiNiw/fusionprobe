import numpy as np

import fusionprobe as fp

labels = np.arange(200) % 2
inputs = {"image": labels.copy(), "text": labels.copy()}
inputs["image"][:10] ^= 1


def checkpoint(name):
    def predict(batch):
        signal = batch[name]
        return np.column_stack([1 - signal, signal])

    return fp.audit(predict, inputs, labels, pairwise=True)


before = checkpoint("image")
after = checkpoint("text")
print(before.summary(), after.summary(), sep="\n\n")
print("Reliance changes:", fp.compare(before, after).changes)
after.to_html("audit.html")
before.assert_reliance("image", min_drop=0.25)
