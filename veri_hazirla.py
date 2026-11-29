import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ozellik import Mel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham", default="data/ham")
    ap.add_argument("--cikti", default="data/mel")
    a = ap.parse_args()
    ham = Path(a.ham)
    siniflar = sorted(d.name for d in ham.iterdir() if d.is_dir() and not d.name.startswith("_"))
    dogrulama = set((ham / "validation_list.txt").read_text().split())
    test = set((ham / "testing_list.txt").read_text().split())
    bolum = {"egitim": [], "dogrulama": [], "test": []}
    for s in siniflar:
        for f in sorted((ham / s).glob("*.wav")):
            ad = s + "/" + f.name
            b = "test" if ad in test else "dogrulama" if ad in dogrulama else "egitim"
            bolum[b].append((ad, siniflar.index(s)))
    print({k: len(v) for k, v in bolum.items()}, len(siniflar), "sinif", flush=True)

    mel = Mel().cuda()
    Path(a.cikti).mkdir(parents=True, exist_ok=True)
    for b, liste in bolum.items():
        x = np.zeros((len(liste), 40, 101), np.float16)
        for i in range(0, len(liste), 512):
            parca = []
            for ad, _ in liste[i:i + 512]:
                s, sr = sf.read(ham / ad, dtype="float32")
                assert sr == 16000
                # 1 saniyeden kisa kayitlari sona sifir ekleyerek tamamliyorum
                parca.append(np.pad(s[:16000], (0, max(0, 16000 - len(s)))))
            with torch.no_grad():
                x[i:i + len(parca)] = mel(torch.from_numpy(np.stack(parca)).cuda()).cpu().numpy()
            if i % 10240 == 0:
                print(b, i, len(liste), flush=True)
        np.save(Path(a.cikti) / (b + "_x.npy"), x)
        np.save(Path(a.cikti) / (b + "_y.npy"), np.array([y for _, y in liste], np.int64))
        Path(a.cikti, b + "_dosya.txt").write_text("\n".join(ad for ad, _ in liste), encoding="utf-8")
    Path(a.cikti, "siniflar.txt").write_text("\n".join(siniflar), encoding="utf-8")
