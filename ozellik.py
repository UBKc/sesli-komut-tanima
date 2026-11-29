import math

import torch


def mel_filtre(n_fft, n_mel, sr, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    hz_mel = lambda f: 2595 * math.log10(1 + f / 700)
    mel_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    noktalar = torch.linspace(hz_mel(fmin), hz_mel(fmax), n_mel + 2)
    hz = torch.tensor([mel_hz(m) for m in noktalar])
    frekans = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    f = torch.zeros(n_mel, n_fft // 2 + 1)
    for i in range(n_mel):
        sol, orta, sag = hz[i], hz[i + 1], hz[i + 2]
        f[i] = torch.clamp(torch.minimum((frekans - sol) / (orta - sol), (sag - frekans) / (sag - orta)), min=0)
    return f


class Mel(torch.nn.Module):
    # torchaudio kurmamak icin log-mel i kendim hesapliyorum: 30 ms pencere, 10 ms kayma, 40 bant
    def __init__(self, sr=16000, n_fft=480, kayma=160, n_mel=40):
        super().__init__()
        self.n_fft, self.kayma = n_fft, kayma
        self.register_buffer("pencere", torch.hann_window(n_fft))
        self.register_buffer("filtre", mel_filtre(n_fft, n_mel, sr))

    def forward(self, s):
        spek = torch.stft(s, self.n_fft, self.kayma, window=self.pencere, return_complex=True).abs() ** 2
        return torch.log(self.filtre @ spek + 1e-6)
