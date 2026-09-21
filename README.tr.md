<p align="right">
  <a href="README.md">English</a> &nbsp;·&nbsp; <b>Türkçe</b>
</p>

<div align="center">

# SignLanguageTranslator

**Gerçek zamanlı Amerikan İşaret Dili (ASL) parmak alfabesi tanıma**
YOLOv8 · OpenCV · CUDA 12.8

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.131-0B23A9)](https://ultralytics.com)
[![mAP50](https://img.shields.io/badge/test%20mAP50-0.953-16a34a)](#sonuçlar)
[![Speed](https://img.shields.io/badge/uçtan--uca-131%20FPS-2563eb)](#çıkarım-hızı)
[![License](https://img.shields.io/badge/lisans-MIT-8a8a8a)](LICENSE)

<img src="assets/hero.png" width="820" alt="Çevirmen arayüzü">

<sub>Uygulamanın kendi tespit ve çizim koduyla bir doğrulama görüntüsü üzerinde üretildi.
El bilerek merkezden uzağa yerleştirildi: köşe parantezleri modelin eli bulduğu yere oturur.
Canlı güven skoru, oylama ilerleme çubuğu, aday paneli ve altyazı şeridinde bir yazım düzeltmesi.</sub>

</div>

---

## Genel bakış

ASL parmak alfabesini okuyup bir altyazı şeridine yazan bir webcam penceresi. El, kadrajın
herhangi bir yerinde bulunur ve kareler arasında takip edilir; bir harf yazılmadan önce tahminler
kısa bir kayan pencere üzerinde toplanır ve biten her kelime, modelin ölçülmüş karışma profilini
bilen bir yazım düzeltmesinden geçer. Ortaya çıkan metin klavyeyle düzenlenebilir ve diske
kaydedilebilir.

| | |
|---|---|
| **Görev** | 26 sınıflı nesne tespiti (A–Z), kare başına bir el |
| **Model** | YOLOv8n — 3,0 M parametre, 8,1 GFLOPs |
| **Eğitim verisi** | 504 özgün kaynak görüntü (3× artırma sonrası 1512) |
| **Test mAP50** | Hiç görülmemiş 72 görüntüde **0,953** |
| **Gecikme** | Uçtan uca **7,6 ms/kare** (131 FPS) |
| **Eğitim süresi** | 7,4 dakika, 65 epoch, RTX 5070 Ti |

---

## İşlem hattı

```mermaid
flowchart TB
    A["Webcam 1280×720 @ 30 FPS"] --> B{"El takipte mi?"}
    B -- hayır --> S["Izgara taraması<br/>21 pencere, tek toplu çağrı<br/>20 ms"]
    S --> B
    B -- evet --> C["Son kutunun 1,7 katını kırp<br/>el ~%50 doldurur"]
    C --> D["YOLOv8n<br/>7,6 ms"]
    D --> E{"güven ≥ 0,70?"}
    E -- hayır --> F["Harf yazılmaz"]
    E -- evet --> G["Çoğunluk oyu<br/>son 6 karenin 5'i"]
    G --> H["4 kare bekleme"]
    H --> I["Harfi ekle"]
    I --> J{"boşluk basıldı mı?"}
    J -- evet --> K["Karışma-farkındalı<br/>yazım düzeltmesi"]
    K --> L["Altyazı şeridi"]
    J -- hayır --> L
```

Eli sınıflandırmadan önce *bulmak*, projenin yükünü taşıyan tasarım kararıdır — bkz.
[Tasarım kararları](#tasarım-kararları).

---

## Sonuçlar

Eğitim, `torch 2.11.0+cu128` ile RTX 5070 Ti (Blackwell, `sm_120`) üzerinde koştu.
100 epoch istendi; erken durdurma 65. epoch'ta devreye girdi ve en iyi ağırlıklar
**45. epoch**'tan geldi.

| Bölüm | Görüntü | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| doğrulama (val) | 144 | 0,887 | 0,870 | 0,949 | 0,796 |
| **test** (hiç dokunulmadı) | 72 | **0,913** | **0,854** | **0,953** | **0,802** |

**Genelleme farkı: `−0,004`.** Test bölümü doğrulamadan çok az *daha yüksek* skor aldı.
`best.pt` doğrulama setine göre seçildiğinden, sıfıra yakın bir fark, ağın 504 eğitim
görüntüsünü ezberlemek yerine el geometrisini öğrendiğinin eldeki en güçlü kanıtıdır.

Doğrulama setinde Top-1 harf doğruluğu: **%88,2** (`güven ≥ 0,25` ile 127 / 144).

### Eğitim eğrileri

![Eğitim eğrileri](assets/training_curves.png)

Sol panel, doğrulama mAP'sinin 20. epoch civarında plato yaptığını ve 45'te zirveye ulaştığını
gösteriyor. Sağ panel eğitimin neden durdurulduğunun cevabı: eğitim kutu kaybı düşmeye devam
ederken doğrulama kutu kaybı yukarı sürükleniyor. Bu açılan makas modelin ezberlemeye başlaması,
ve 45. epoch'tan sonrası boşa harcanmış hesaplama.

Erken durdurma, Ultralytics'in *fitness* metriğine karşı `patience=20` kullanır; 8.4.x'te bu
metrik doğrudan mAP50-95'tir (`best.pt` içinde saklanan `fitness` alanıyla doğrulandı). Bunun
doğrudan train/val kayıp farkını değil, *doğrulama performansının platoya girmesini* izlediğine
dikkat edin — aşırı öğrenmeye karşı asıl koruma, `best.pt`'nin yalnızca fitness iyileştiğinde
üzerine yazılmasıdır.

### Sınıf bazlı performans

![Sınıf bazlı mAP50](assets/per_class.png)

Örnek sayıları her harfin altına bilerek yazıldı. Test bölümünde çoğu sınıfın 1–5 örneği var;
dolayısıyla tek başına bir 0,99 pek bilgi taşımıyor. Önemli olan toplam ve belirgin aykırılar.
`I` hem doğrulamada (0,53) hem testte (0,57) zayıf — iki bağımsız küçük örneklemin uyuşması,
bunu gürültü değil gerçek bir zayıflık yapar.

### Çıkarım hızı

Ultralytics görüntü başına 1,0 ms saf model süresi raporluyor. Sentetik 1280×720 kareler
üzerinde ölçülen uçtan uca uygulama süreleri kırpma, ön işleme, NMS ve Python yükünü içerir:

| Yol | Kare başına | FPS |
|---|---|---|
| El takipte (normal durum) | 7,6 ms | **131** |
| Izgara taraması, el bulundu | 20 ms | 50 |
| Izgara taraması, boş kare (en kötü durum) | 14,8 ms | 67 |

Izgara taraması yalnızca el takipte değilken çalışır. 21 pencereyi döngüyle tek tek göndermek
yerine tek bir `predict` çağrısında toplamak burada çok şey değiştiriyor — döngü ~150 ms
sürüyordu, bu da el kadrajdan her çıktığında pencereyi gözle görülür şekilde takılttırırdı.

En kötü yol bile 30 FPS'lik webcam'i 2× fazlasıyla karşılıyor; yani karar penceresini sınırlayan
şey hesaplama değil, insanın eli sabit tutma hızıdır.

---

## Hata analizi

![Karışan çiftler](assets/confusion_pairs.png)

Sık görülen her karışma, gerçekten birbirine benzeyen el şekilleri arasında:

| Çift | Oran | Neden |
|---|---|---|
| A → T | 2/5 | İkisi de kapalı yumruk; yalnızca başparmağın yeri farklı |
| K → V | 2/6 | İkisinde de işaret ve orta parmak kalkık |
| V → W | 2/5 | İki parmak vs üç parmak |
| Y → I | 2/8 | İkisinde de serçe parmak açık |
| C ↔ O | 1'er | İkisi de yuvarlak el şekli |

Hataların A → W gibi rastgele değil, geometrik olarak makul olması, ağın arka plan izlerine
değil el şekline odaklandığını düşündürüyor.

Kapalı yumruk ailesi en zor durum:

![A, T ve S karşılaştırması](assets/fist_family.jpg)

On beş eğitim görüntüsü, üç sınıf, tek ayırt edici özellik: başparmağın nerede durduğu.
**A**'da yumruğun yanına yaslanır, **T**'de işaret ve orta parmak arasından çıkar, **S**'de öne
çaprazlanır. El, başparmak görünmeyecek şekilde döndürüldüğünde A ve T tek bir kareden hiçbir
çözünürlükte ayrılamaz.

---

## Veri seti

[ASL Alphabet](https://universe.roboflow.com/burak-yildirim/american-sign-language-alphabet-miocm-338or/dataset/1)
— Roboflow, CC BY 4.0. 26 sınıf, görüntü başına tam olarak bir sınırlayıcı kutu.

| Bölüm | Dosya | Özgün kaynak görüntü |
|---|---|---|
| train | 1512 | 504 (3× Roboflow artırması) |
| valid | 144 | 144 |
| test | 72 | 72 |

**Sızıntı eğitimden önce kontrol edildi.** Roboflow her kaynak fotoğraf için
`A0_jpg.rf.<hash>.jpg` gibi adlarla üç artırılmış kopya üretir; aynı fotoğrafın kopyaları bir
bölümün iki tarafına düşerse doğrulama skorları şişer. Kaynak adlarının bölümler arası kesişimi
boş küme döndürdü, dolayısıyla yukarıdaki sayılar güvenilir.

Görüntüler bu depoya eklenmedi. `data/data.yaml` Roboflow adresini taşıyor — YOLOv8 dışa
aktarımını indirip `train/`, `valid/`, `test/` klasörlerini `data/` altına yerleştirin.

---

## Kurulum

> [!IMPORTANT]
> PyTorch'u **önce ve ayrı** kurun. PyPI'daki varsayılan tekerlek Windows'ta CPU-only'dir ve
> Blackwell kartlarda (`sm_120`, RTX 50 serisi) bu, belirgin bir sebep göstermeden
> `torch.cuda.is_available() == False` üretir. Düz bir `pip install torch`, zaten CPU derlemesi
> kuruluysa yeniden kurulumu sessizce atlar — `--force-reinstall` bu yüzden var.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Eğitimden önce doğrulayın — önemli olan `+cu128` soneki:

```bash
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

```
2.11.0+cu128 True
```

> [!NOTE]
> **NVIDIA GPU yok mu?** Çevirmen, değerlendirme ve veri toplama betikleri otomatik olarak
> CPU'ya düşer — 7,6 ms yerine kare başına onlarca milisaniye bekleyin, yine de kullanılabilir.
> Eğitim (`train.py`) CUDA gerektirir.
> **Linux / macOS:** `.venv\Scripts\python.exe` yerine `.venv/bin/python` kullanın ve
> platformunuza uygun PyTorch tekerleğini [pytorch.org](https://pytorch.org/get-started/locally/)
> adresinden seçin.

---

## Kullanım

```bash
.venv\Scripts\python.exe train.py                    # eğitim, erken durdurmalı 100 epoch
.venv\Scripts\python.exe evaluate.py                 # val + test metrikleri, aşırı öğrenme kontrolü
.venv\Scripts\python.exe signLanguageTranslator.py   # canlı çevirmen
.venv\Scripts\python.exe capture_data.py A T S       # kendi eğitim örneklerinizi ekleyin
.venv\Scripts\python.exe tools\make_report_assets.py # bu README'deki grafikleri yeniden üretir
```

Eğitilmiş bir `best.pt` depoyla birlikte geliyor; çevirmen önce eğitmeye gerek kalmadan çalışır.
`capture_data.py`, farklı kişilerden gelen örnekler ayırt edilebilsin diye `--n` (harf başına
örnek, varsayılan 20) ve `--prefix` (dosya adı öneki, varsayılan `webcam`) argümanlarını kabul eder.

### Çevirmen tuşları

| Tuş | İşlev |
|---|---|
| <kbd>q</kbd> | Çıkış |
| <kbd>c</kbd> | Metni temizle |
| <kbd>space</kbd> | Boşluk ekle |
| <kbd>b</kbd> | Son harfi sil |
| <kbd>s</kbd> | Metni `output/` altına kaydet |
| <kbd>d</kbd> | Teşhis — güven skorlarıyla en yüksek 3 aday harf |
| <kbd>a</kbd> | Yazım düzeltmesini aç/kapat |
| <kbd>r</kbd> | Takip / sabit kare modu arasında geçiş |
| <kbd>+</kbd> / <kbd>-</kbd> | Sabit kare modunda kare boyutu |

Uygulama **sabit kare modunda** açılır: elinizi ortadaki köşe parantezli karenin içinde tutun.
Oylama biriktikçe kehribar çubuk dolar; dolduğunda harf altyazı şeridine eklenir. Boşluğa basmak
az önce biten kelimeyi düzeltir ve yapılan değişiklik metnin üstünde gösterilir.

<kbd>r</kbd>, parantezlerin eli kadrajın her yerinde izlediği **serbest takibe** geçer. Bu daha
rahattır, ama arka planın tamamını da modele açar — bir yüz ya da desenli bir yorgan harf olarak
algılanabilir. Sabit kare modu varsayılandır çünkü bunu yapısal olarak imkânsız kılar.

---

## Tasarım kararları

### Önce bul, sonra sınıflandır — ölçek uyuşmazlığını kapatmak

Eğitim görüntülerinde el kadrajın kabaca %70'ini dolduruyor. 1280×720 bir webcam'de rahat bir
mesafede ise %10'a yakın yer kaplıyor — ağın hiç görmediği bir ölçek. Tam kareyi modele vermek,
raporlanan mAP ne kadar iyi olursa olsun ya hiç tespit üretmiyor ya da eşiğin altında güven
skorları veriyor.

İlk sürüm bunu görüntünün ortasında sabit bir kareyle çözdü: kırp, sınıflandır, kutuyu geri
haritala. İşe yaradı, ama kullanıcıyı elini bir kutunun içinde tutmaya zorladı — bir demonun
kırılgan olduğunun en belirgin işareti.

Serbest takip (<kbd>r</kbd>) kırpmayı korur, kutuyu kaldırır:

- **Takipte.** İşlenen bölge, son bilinen el kutusunun 1,7 katı. El bunun kabaca yarısını
  doldurur; bu, güvenle tespit edecek kadar eğitim dağılımına yakındır ve yeni konum ile harf
  aynı geçişten çıkar — 7,6 ms.
- **Kayıp.** Yirmi bir üst üste binen kare pencere kadrajı döşer ve modele **tek bir toplu
  çağrı** olarak gider. Burada yalnızca konum gerekli, bu yüzden `imgsz=320` ve `conf=0.30` ile
  koşar. 1280×720 karede 140 piksele kadar küçük bir el tespit edildiği ölçüldü.

Taramayı toplu göndermek bir mikro-optimizasyon değil. 21 pencere üzerinde döngü kare başına
~150 ms sürüyordu; bu, el kadrajdan her çıktığında gözle görülür bir takılmaya dönüşür. Tek toplu
çağrı ~20 ms.

**Takibin bir değil iki eşiğe ihtiyacı var.** Kilitlenmek `conf ≥ 0.60` ister; kilidi *sürdürmek*
`conf ≥ 0.45`. Önceki bir sürüm yalnızca kırpımın herhangi bir kutu döndürüp döndürmediğine
bakıyordu; tespit geçişi aday panelini doldurmak için `conf = 0.10`'da koştuğundan neredeyse her
şey bu koşulu sağlıyordu — takipçi bir yüze ya da bir mobilya parçasına kilitlendiğinde asla
bırakmıyordu. Bırakma eşiği, art arda 6 düşük güvenli kareden sonra kilidi düşürür.

Bu modda arka plan modele açık olduğundan, sabit kare varsayılan kalır ve serbest takip isteğe
bağlıdır.

### Debounce, kare düzeyindeki gürültüyü kararlı metne çevirir

Bir harf, **son 6 karenin 5'ini** kazandığında (~0,2 s) yazılır; ardından elinizi indirirken aynı
harfin yeniden tetiklenmemesi için **4 karelik bir bekleme** gelir.

Art arda aynı tahmin dizisi yerine kayan pencere oylaması kullanıldı. Katı bir dizide tek bir
düşen kare sayacı sıfırlar; dolayısıyla pencereyi kısaltmak harf girişini hızlandırmak yerine
zorlaştırır — hata kullanıcı için görünmezdir, yalnızca tutmaya devam eder. Çoğunluk oyu aynı
gecikmede altıda bir kötü kareyi tolere eder. ROI'nin altındaki bir ilerleme çubuğu oylamanın ne
kadar ilerlediğini gösterir; bu, harfin ne zaman yazılacağı konusundaki tahmin yürütmeyi ortadan
kaldırır.

### Yüksek güven eşiği, hata yerine kaçırmayı tercih eder

`conf = 0.70`'te yanlış sınıflandırmaların çoğu çıtanın altında kalır ve *yanlış harf* yerine
*hiç harf* üretmez. Bir metin girişi arayüzü için bir kaçırma, bir jestin tekrarına mal olur;
yanlış bir karakter ise bir backspace'e mal olur ve okuma akışını bozar. Debounce ile birlikte,
geçici bir K→V titremesinin çıktıya ulaşması için 6 karenin 5'ini kazanması gerekir.

### Yazım düzeltmesi, ölçülmüş karışma matrisini yeniden kullanır

Modelin hataları düzgün dağılmıyor: A↔T, K↔V, V↔W ve Y↔I çoğunluğu oluşturuyor, çünkü bu el
şekilleri gerçekten birbirine benziyor. Düz bir düzenleme uzaklığı (edit distance) düzelticisi bu
bilgiyi çöpe atar.

Bunun yerine, ölçülmüş karışabilir harfler arasındaki ikameler rastgele olanlardan daha ucuza mal
olur — A↔T için 0,35, ilgisiz bir çift için 1,0. <kbd>space</kbd> ile uygulanan düzeltme bu
sayede modelin *muhtemelen* bozduğu kelimeyi tercih eder:

```
HELLT  →  HELLO        VATER  →  WATER        HOVSE  →  HOUSE
KAT    →  CAT          MAME   →  NAME         XQZJ   →  (değişmez)
```

Maliyet bütçesi kelime uzunluğuyla ölçeklenir (`0.34 × uzunluk`, en az 1,0); kısa bir kelime bir
ucuz düzeltme alır ve anlamsız diziler en yakın sözlük girdisine zorlanmak yerine olduğu gibi
bırakılır. `resources/words_en.txt` içindeki liste 1195 yaygın İngilizce kelime içerir ve daha
büyük herhangi bir kelime listesiyle değiştirilebilir.

### Veri toplama kendi kendini etiketler

`capture_data.py`, eli bulmak için mevcut modeli kullanır ve tahmin edilen sınıfı sizin
belirttiğiniz harfle değiştirir. Konumlandırma zaten güçlü (mAP50 0,95); daha fazla veriye
yalnızca ince ayrımlı sınıflandırmanın ihtiyacı var, dolayısıyla kutuları elle çizmek için bir
neden yok. Çıkışta `labels.cache` dosyasını da siler — Ultralytics etiket manifestini önbelleğe
alır ve temizlenmezse yeni toplanan görüntüler bir sonraki eğitimde sessizce yok sayılır.

---

## Proje yapısı

```
├── train.py                     GPU ön koşul kontrolü + erken durdurmalı eğitim
├── evaluate.py                  aşırı öğrenme kontrolü olarak val/test karşılaştırması
├── capture_data.py              kendi kendini etiketleyen webcam veri toplama
├── signLanguageTranslator.py    canlı çevirmen
├── autocorrect.py               karışma-farkındalı yazım düzeltmesi
├── resources/
│   └── words_en.txt             1195 kelimelik İngilizce sözlük
├── tools/
│   └── make_report_assets.py    bu README'deki her grafiği yeniden üretir
├── data/
│   └── data.yaml                veri seti yapılandırması (görüntüler depoda yok)
├── runs/asl_v1/
│   ├── weights/best.pt          eğitilmiş model, 6,3 MB
│   ├── results.csv              epoch başına metrikler
│   └── *.png                    Ultralytics grafikleri
└── assets/                      README görselleri
```

---

## Bilinen sınırlamalar

**J ve Z çalışamaz.** ASL'de ikisi de havada çizilerek yapılır. Tek kareli bir dedektörün hareket
için hiçbir temsili yoktur; model bu veri setindeki statik bitiş pozunu öğrenir — bu, veri
setinde iyi skor alır ama gerçek işarete karşılık gelmez. Çözüm daha iyi bir dedektör değil,
zamansal bir model (ör. bir landmark dizisi üzerinde LSTM ya da transformer) gerektirir.

**Kapalı yumruk ailesi güvenilmez.** A, T ve S yalnızca başparmağın yerleşimiyle ayrılır ve
başparmak sıkça görünmez. Ölçülen oranlar [Hata analizi](#hata-analizi) bölümünde.

**Tek kişi, tek oda.** Veri seti tek bir kişinin eli, tek bir ten rengi ve birkaç iç mekân arka
planından oluşuyor. Farklı bir elde ya da farklı ışıkta doğruluk daha düşük olacaktır.
`capture_data.py` bu açığı belirli bir kurulumda kapatmak için var — yalnızca sorunlu harfleri
değil 26 harfin tamamını toplayın, aksi halde model kestirme olarak "bu kamera ⇒ bu sınıflar"
ilişkisini öğrenebilir.

**Sınıf bazlı metrikler gürültülü.** Test bölümünde birkaç harfin 1–3 örneği var; E ve L ise bu
bölümde hiç yok. Tek tek sınıf skorları kesin olarak okunmamalı.

---

## Yol haritası

- [ ] 26 harfin tamamında webcam ile toplanan örneklerle ince ayar
- [ ] J ve Z için zamansal model
- [x] Üretilen karakter akışı üzerinde kelime düzeyinde otomatik düzeltme
- [x] Sabit ROI kutusunun el takibi lehine kaldırılması
- [ ] CUDA iş istasyonu dışında dağıtım için ONNX / TensorRT dışa aktarımı

---

## Lisans

Kod MIT Lisansı ile yayımlanmıştır — bkz. [LICENSE](LICENSE).
Veri seti: CC BY 4.0, yukarıda atıfta bulunulmuştur.
