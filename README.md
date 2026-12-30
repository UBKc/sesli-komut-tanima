# Sesli Komut Tanıma

*Keyword spotting on Google Speech Commands v0.02: 35 one-second English words, official split. A small CNN (245k parameters) on log-mel features computed with my own PyTorch code, trained on my RTX 3050 Ti in under 8 minutes. Test accuracy 96.3% (96.1% with a second seed). The ONNX export (0.96 MB) gives identical predictions and runs in about 0.34 ms per clip on the CPU.*

Portfolyomdaki projeler görüntü, metin ve tablo verisi üzerineydi. Ses verisiyle hiç çalışmamıştım. Bu projede sesin nasıl bir görüntüye (spektrograma) çevrildiğini kendim yazmak ve telefon ya da Raspberry Pi gibi küçük bir cihazda çalışabilecek kadar küçük bir model yapmak istedim.

## Veri

[Speech Commands v0.02](https://arxiv.org/abs/1804.03209) (Warden, 2018; CC BY 4.0). Binlerce farklı kişinin söylediği 1 saniyelik kayıtlar, 16 kHz. 35 kelimenin hepsini kullandım. Bölme, veri setiyle gelen `validation_list.txt` ve `testing_list.txt` dosyalarına göre. Bu listeler konuşmacıya göre ayrılmış, yani aynı kişinin sesi hem eğitimde hem testte yok.

| | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Kayıt | 84.843 | 9.981 | 11.005 |

Sınıflar dengeli değil. v0.02'de eklenen 5 kelimenin (backward, follow, forward, learn, visual) eğitimde 1.256-1.346 örneği var, en kalabalık sınıfın 3.250. Arka plan gürültüsü kayıtlarını kullanmadım.

## Yöntem

**Özellik (`ozellik.py`):** torchaudio kurmamak için log-mel spektrogramı kendim yazdım: 30 ms Hann penceresi, 10 ms kayma, 40 mel bandı, logaritma. Her kayıt 40x101'lik bir "görüntü" oluyor. 1 saniyeden kısa kayıtların sonuna sıfır ekledim. Bütün kayıtların özelliklerini bir kez hesaplayıp diske kaydettim (`veri_hazirla.py`), eğitim sırasında wav dosyası okunmuyor.

**Model (`egitim.py`):** 4 konvolüsyon bloğu (32-64-128-128 kanal, BatchNorm, ReLU, 3 tanesinde max pooling), global ortalama ve tek bir tam bağlı katman. Toplam 245 bin parametre. Her örneği kendi içinde normalize ediyorum, böylece kaydın ses seviyesi önemini yitiriyor.

**Eğitim:** Bütün eğitim verisi (FP16, yaklaşık 700 MB) ekran kartının belleğinde duruyor, bu yüzden bir epoch 15 saniye sürüyor. Veri artırma olarak ±100 ms zaman kaydırma ve SpecAugment tarzı maskeler (frekans ve zaman şeritlerini örneğin ortalamasıyla kapatma) kullandım. AdamW, OneCycle (en yüksek 3e-3), etiket yumuşatma 0,1, batch 256, 30 epoch. En iyi epoch'u doğrulama doğruluğuna göre seçtim.

**Dağıtım:** Modeli ONNX'e çevirip ONNX Runtime ile işlemcide test ettim. Gecikme: 30 ısınma + 200 tekrarın ortancası, batch 1, sadece model (özellik çıkarma hariç).

## Sonuçlar

| | Seed 0 | Seed 1 |
|---|---|---|
| Test doğruluğu (11.005 kayıt) | **%96,30** | %96,11 |
| Doğrulama doğruluğu | %96,39 | %96,34 |
| En iyi epoch | 29 | 27 |
| Eğitim süresi | 7,6 dk | 7,6 dk |

ONNX (seed 0):

| | |
|---|---|
| Boyut | 0,96 MB |
| Test doğruluğu | %96,30 (PyTorch ile tahminlerin %100'ü aynı) |
| İşlemci gecikmesi, ONNX Runtime | 0,34 ms |
| İşlemci gecikmesi, PyTorch (4 iş parçacığı) | 2,10 ms |

![sınıflara göre doğruluk](sonuclar/sinif_dogrulugu.png)

En çok karışan kelimeler (test, seed 0):

| Gerçek | Tahmin | Kayıt |
|---|---|---|
| forward | four | 18 |
| tree | three | 17 |
| go | no | 10 |
| wow | one | 9 |
| off | up | 7 |
| forward | follow | 6 |

![karışıklık matrisi](sonuclar/karisiklik_matrisi.png)

## Çıkardığım sonuçlar

- **En çok karışan çiftler birbirine benzeyen kelimeler.** "tree"/"three", "go"/"no", "forward"/"four", "off"/"up" gibi. Kelimenin başı aynı olunca ya da tek bir ses farklı olunca model karıştırıyor. "tree" kayıtlarının 17'si "three" sanılmış. Ama hatalar geniş dağılıyor: yukarıdaki tablodaki altı satır, 407 hatanın sadece 67'si.
- **En kötü sınıflar az örneği olan yeni kelimeler.** En düşük doğruluk forward (%83,9), tree (%86,5), follow (%89,5) ve learn (%90,7). forward, follow ve learn, eğitimde en az örneği olan sınıflar arasında. Az veri ve benzer bir kelimenin olması birleşince doğruluk düşüyor.
- **Seed değişince sonuç çok az oynuyor** (%96,30 ve %96,11). Zatürre projesindeki kadar değişkenlik yok, çünkü burada test seti 11 bin kayıt ve doğrulama ile test aynı kaynaktan geliyor.
- **Küçük bir model yeterli.** 1 MB'tan küçük bir model işlemcide 1 ms'nin altında çalışıyor. Raspberry Pi'de denemedim, ama atık kutusu projesindeki gibi bir cihazda sesli komut için yeterli olacağını düşünüyorum (bu benim tahminim).
- **ONNX Runtime ile PyTorch hız karşılaştırması tam adil değil.** PyTorch'u 4 iş parçacığıyla sınırladım, ONNX Runtime kendi varsayılanını kullandı. Yine de bu kadar küçük bir modelde farkın çoğu PyTorch'un her çağrıdaki ek yükünden geliyor olabilir (tahminim).

## Sınırlar

- Sadece 35 kelimeyi ayırıyor. Gerçek bir uygulamada "bilinmeyen kelime" ve "sessizlik" sınıfları da gerekir, ben eklemedim.
- Testteki kayıtlar temiz. Gürültülü ortamda nasıl çalıştığını ölçmedim.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `ozellik.py` | log-mel spektrogram (mel filtre bankası dahil) |
| `veri_hazirla.py` | wav dosyalarını okuyup resmi bölmeye göre özellikleri kaydediyor |
| `egitim.py` | model, veri artırma ve eğitim |
| `degerlendir.py` | test, karışıklık matrisi, ONNX dönüşümü ve gecikme ölçümü |
| `sonuclar/` | eğitim geçmişi, test sonuçları, tahminler ve grafikler |

## Çalıştırma

Özellik çıkarma, eğitim ve değerlendirme NVIDIA ekran kartı istiyor. Windows'ta normal kurulum PyTorch'un işlemci sürümünü getirdiği için önce CUDA sürümünü kurmak gerekiyor.

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz dosyasini (2,4 GB) indirip data/ham klasorune ac
python veri_hazirla.py --ham data/ham
python egitim.py
python degerlendir.py --onnx
python egitim.py --seed 1 --kayit model/komut_s1.pt --ek _s1
python degerlendir.py --kayit model/komut_s1.pt --ek _s1
```

## Lisans

Kod MIT. Speech Commands v0.02 CC BY 4.0 (Pete Warden, Google).
