import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from egitim import KomutAgi, tahmin, yukle

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel", default="data/mel")
    ap.add_argument("--kayit", default="model/komut.pt")
    ap.add_argument("--ek", default="")
    ap.add_argument("--onnx", action="store_true")
    a = ap.parse_args()
    siniflar = Path(a.mel, "siniflar.txt").read_text(encoding="utf-8").split()
    model = KomutAgi(len(siniflar)).cuda()
    model.load_state_dict(torch.load(a.kayit, map_location="cuda"))
    xt, yt = yukle(a.mel, "test", "cuda")
    pt = tahmin(model, xt).cpu().numpy()
    yt = yt.cpu().numpy()
    km = np.zeros((len(siniflar), len(siniflar)), int)
    np.add.at(km, (yt, pt), 1)
    sinif_dogruluk = {s: round(km[i, i] / km[i].sum(), 4) for i, s in enumerate(siniflar)}
    karisan = []
    for i in range(len(siniflar)):
        for j in range(len(siniflar)):
            if i != j and km[i, j] > 0:
                karisan.append((int(km[i, j]), siniflar[i], siniflar[j]))
    karisan.sort(reverse=True)
    sonuc = {"test_dogruluk": round(float((pt == yt).mean()), 4), "test": int(len(yt)),
             "sinif_dogruluk": sinif_dogruluk,
             "en_cok_karisan": [{"gercek": g, "tahmin": t, "adet": n} for n, g, t in karisan[:10]]}

    if a.onnx:
        import onnxruntime as ort
        Path("model").mkdir(exist_ok=True)
        model.eval().cpu()
        torch.onnx.export(model, torch.zeros(1, 40, 101), "model/komut.onnx", input_names=["mel"], output_names=["skor"],
                          dynamic_axes={"mel": {0: "b"}, "skor": {0: "b"}}, dynamo=False)
        oturum = ort.InferenceSession("model/komut.onnx", providers=["CPUExecutionProvider"])
        xc = xt.float().cpu().numpy()
        po = np.concatenate([oturum.run(None, {"mel": xc[i:i + 1024]})[0].argmax(1) for i in range(0, len(xc), 1024)])
        # gecikme: 30 isinma + 200 tekrarin ortancasi, batch 1, sadece model
        sureler = {}
        for ad, f in (("onnx_cpu", lambda x: oturum.run(None, {"mel": x})), ("pytorch_cpu", lambda x: model(torch.from_numpy(x)))):
            torch.set_num_threads(4)
            ornek = xc[:1]
            with torch.no_grad():
                for _ in range(30):
                    f(ornek)
                s = []
                for k in range(200):
                    t = time.perf_counter()
                    f(xc[k:k + 1])
                    s.append((time.perf_counter() - t) * 1000)
            sureler[ad] = round(float(np.median(s)), 3)
        sonuc["onnx"] = {"dogruluk": round(float((po == yt).mean()), 4), "pytorch_ile_ayni_tahmin": round(float((po == pt).mean()), 4),
                         "boyut_kb": round(Path("model/komut.onnx").stat().st_size / 1024, 1), "gecikme_ms": sureler}

        fig, ax = plt.subplots(figsize=(11, 10))
        oran = km / km.sum(1, keepdims=True)
        ax.imshow(oran, cmap="Blues", vmax=0.2)
        ax.set_xticks(range(len(siniflar)), siniflar, rotation=90, fontsize=8)
        ax.set_yticks(range(len(siniflar)), siniflar, fontsize=8)
        ax.set_xlabel("tahmin")
        ax.set_ylabel("gerçek")
        ax.set_title("test karışıklık matrisi (satır oranı, renk 0,2'de doymuş)")
        plt.tight_layout()
        plt.savefig("sonuclar/karisiklik_matrisi.png", dpi=120)
        plt.close()

        sirali = sorted(sinif_dogruluk.items(), key=lambda k: k[1])
        fig, ax = plt.subplots(figsize=(7, 8))
        ax.barh([k for k, _ in sirali], [v * 100 for _, v in sirali], color="#3b75af")
        ax.set_xlim(70, 100)
        ax.set_xlabel("test doğruluğu (%)")
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        plt.savefig("sonuclar/sinif_dogrulugu.png", dpi=130)
        plt.close()

    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/test%s.json" % a.ek).write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save("sonuclar/tahmin_test%s.npy" % a.ek, pt)
    print(json.dumps({k: v for k, v in sonuc.items() if k != "sinif_dogruluk"}, ensure_ascii=False), flush=True)
