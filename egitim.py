import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def blok(g, c, havuz=True):
    k = [nn.Conv2d(g, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
    return nn.Sequential(*k, nn.MaxPool2d(2)) if havuz else nn.Sequential(*k)


class KomutAgi(nn.Module):
    def __init__(self, sinif=35):
        super().__init__()
        self.govde = nn.Sequential(blok(1, 32), blok(32, 64), blok(64, 128), blok(128, 128, False))
        self.cikis = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, sinif))

    def forward(self, x):
        # x: (batch, 40, 101) log-mel; her ornegi kendi icinde normalize ediyorum
        x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        return self.cikis(self.govde(x[:, None]).mean((2, 3)))


def yukle(klasor, bolum, cihaz):
    x = torch.from_numpy(np.load(Path(klasor) / (bolum + "_x.npy"))).to(cihaz)
    y = torch.from_numpy(np.load(Path(klasor) / (bolum + "_y.npy"))).to(cihaz)
    return x, y


def artir(x):
    # zaman kaydirma ve specaugment tarzi maskeler
    b = x.shape[0]
    kay = torch.randint(-10, 11, (1,)).item()
    x = torch.roll(x, kay, 2)
    for _ in range(2):
        f0 = torch.randint(0, 40, (b, 1, 1), device=x.device)
        fw = torch.randint(0, 6, (b, 1, 1), device=x.device)
        fi = torch.arange(40, device=x.device)[None, :, None]
        t0 = torch.randint(0, 101, (b, 1, 1), device=x.device)
        tw = torch.randint(0, 11, (b, 1, 1), device=x.device)
        ti = torch.arange(101, device=x.device)[None, None, :]
        maske = ((fi >= f0) & (fi < f0 + fw)) | ((ti >= t0) & (ti < t0 + tw))
        # maskelenen yeri sifir degil ornegin ortalamasi yapiyorum, log-mel de sifir anlamsiz
        x = torch.where(maske, x.mean((1, 2), keepdim=True), x)
    return x


@torch.no_grad()
def tahmin(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 1024].float()).argmax(1) for i in range(0, len(x), 1024)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel", default="data/mel")
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kayit", default="model/komut.pt")
    ap.add_argument("--ek", default="")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    cihaz = "cuda"
    xe, ye = yukle(a.mel, "egitim", cihaz)
    xd, yd = yukle(a.mel, "dogrulama", cihaz)
    model = KomutAgi().to(cihaz)
    adim = (len(ye) + a.batch - 1) // a.batch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epoch * adim, pct_start=0.1)
    olcek = torch.amp.GradScaler("cuda")
    gecmis, en_iyi = [], -1
    t0 = time.time()
    for e in range(a.epoch):
        model.train()
        sira = torch.randperm(len(ye), device=cihaz)
        top = 0
        for i in range(adim):
            idx = sira[i * a.batch:(i + 1) * a.batch]
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = nn.functional.cross_entropy(model(artir(xe[idx].float())), ye[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
            top += kayip.item() * len(idx)
        dog = (tahmin(model, xd) == yd).float().mean().item()
        gecmis.append({"epoch": e + 1, "egitim_kayip": round(top / len(ye), 4), "dogrulama_dogruluk": round(dog, 4)})
        print(gecmis[-1], round(time.time() - t0), "sn", flush=True)
        if dog > en_iyi:
            en_iyi = dog
            Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.kayit)
    Path("sonuclar").mkdir(exist_ok=True)
    bilgi = {"gecmis": gecmis, "en_iyi_epoch": max(gecmis, key=lambda g: g["dogrulama_dogruluk"])["epoch"],
             "dogrulama_dogruluk": round(en_iyi, 4), "egitim_dk": round((time.time() - t0) / 60, 1),
             "parametre": sum(p.numel() for p in model.parameters()), "epoch": a.epoch, "batch": a.batch,
             "lr": a.lr, "seed": a.seed, "cihaz": torch.cuda.get_device_name(0)}
    Path("sonuclar/egitim%s.json" % a.ek).write_text(json.dumps(bilgi, indent=2), encoding="utf-8")
