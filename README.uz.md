<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="Topqir: ixcham o'zbekcha matn embedding modeli" width="720">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="https://huggingface.co/rustam1221/topqir-uzbek-embedding">Model</a> ·
  <a href="https://huggingface.co/spaces/rustam1221/topqir-demo">Jonli demo</a> ·
  <a href="examples/">Misollar</a>
</p>

---

**Topqir** o'zbek tilida semantik qidiruv va RAG uchun ixcham matn embedding modeli. U matnni 384 o'lchamli vektorga aylantiradi va o'zbekchani lotin hamda kirill yozuvida bitta til sifatida o'qiydi: bir yozuvdagi savol ikkinchi yozuvdagi hujjatni topadi.

Bu repozitoriyda `topqir` Python paketi, ishga tushirishga tayyor misollar va e'lon qilingan natijalarni qayta chiqaradigan benchmark skriptlari bor. Model vaznlari [Hugging Face](https://huggingface.co/rustam1221/topqir-uzbek-embedding)'da.

## Asosiy jihatlar

- **Haqiqiy o'zbekcha savollarda aniq.** 120 000 ta matn ichida tabiiy savollarda 58,3% aniqlik (birinchi o'rin). 30 marta katta `BAAI/bge-m3` modelida bu 53,6%.
- **Bitta til, ikki yozuv.** Kirill tokenizer ichida lotinga o'tkaziladi. Aralash yozuvli matnlarni oldindan tayyorlash shart emas.
- **Aralash o'zbekchani tushunadi.** Ichida ruscha yoki inglizcha so'z bor o'zbekcha savol, lotinda ham kirillda ham, kerakli hujjatni topadi.
- **Kichik va tez.** int8 OpenVINO faylida 68 MB, bitta protsessor yadrosida har so'rovga 4,8 ms. GPU kerak emas.
- **Matryoshka vektorlar.** 384, 256 yoki 128 o'lcham: indeks 3 martagacha kichrayadi.
- **Hamma joyda ishlaydi.** PyTorch, OpenVINO, ONNX Runtime va transformers.js (Node.js va brauzer).

## Natijalar

Birinchi o'rindagi aniqlik, foizda: to'g'ri matn birinchi bo'lib chiqqan savollar ulushi.

| Test | Savollar / matnlar | **Topqir** | bge-m3 | UTE-1 |
|---|---|---|---|---|
| Tabiiy o'zbekcha savollar | 84 / 120 000 | **58,3** | 53,6 | 47,6 |
| Tabiiy savollar, dastlabki 3 talik | 84 / 120 000 | **81,0** | 70,2 | 72,6 |
| O'zbekcha yangiliklar | 2 017 / 7 078 | 77,8 | 76,0 | **78,3** |
| Belebele, o'zbekcha | 900 / 488 | 83,1 | **84,8** | |
| Belebele, ruscha | 900 / 488 | 75,0 | **90,0** | |
| Belebele, inglizcha | 900 / 488 | 90,6 | **91,3** | |
| Model hajmi | | **68 MB** | 2,2 GB | |

Belebele va yangiliklar natijalarini bitta buyruq bilan qayta chiqarish mumkin: [Benchmarks](docs/benchmarks.md). Tabiiy savollar 84 ta bo'lgani uchun bge-m3 bilan farq statistik xato chegarasi ichida. Ruscha katta ko'p tilli modellarga qaraganda ancha sust.

### Aralash tillar

Belebele'da bir xil 488 matn va 900 savol har tilda bor, shuning uchun bir tildagi savolni boshqa tildagi matnlardan qidirish mumkin.

| Savol → matn | **Topqir** | bge-m3 |
|---|---|---|
| o'zbekcha → o'zbekcha | 83,1 | 84,8 |
| inglizcha → o'zbekcha | 73,6 | 79,4 |
| o'zbekcha → inglizcha | 71,8 | 76,9 |
| o'zbekcha → ruscha | 63,4 | 76,3 |
| ruscha → o'zbekcha | 54,9 | 80,6 |
| Uch til bitta indeksda, o'zbekcha savol | 84,2 | 85,9 |

Bitta gap ichida ruscha yoki inglizcha so'z aralashgan o'zbekcha savollar ("Zarplatadan skolko nalog ushlab qolinadi?") 12 tadan qo'lda yozilgan savol bilan sinaldi. Birinchi o'rinda topilgani:

| Savol | **Topqir** | bge-m3 |
|---|---|---|
| O'zbekcha + ruscha so'z, lotinda | 12 / 12 | 9 / 12 |
| O'zbekcha + ruscha so'z, kirillda | 12 / 12 | 12 / 12 |
| O'zbekcha + inglizcha so'z | 12 / 12 | 12 / 12 |
| Ruscha savol, o'zbekcha hujjat | 9 / 12 | 11 / 12 |

Bu sinov kichik: yo'nalishni ko'rsatadi, isbot emas. To'liq jadval: [Benchmarks](docs/benchmarks.md#mixed-languages).

## O'rnatish

```bash
pip install topqir
```

Protsessorda ishlatish uchun int8 muhitini qo'shing:

```bash
pip install "topqir[openvino]"
```

Python 3.10 yoki undan yangi. Model birinchi ishlatishda Hugging Face'dan yuklab olinadi.

## Tez boshlash

```python
from topqir import SearchIndex, Topqir

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
    "Orol dengizi XX asrning ikkinchi yarmida keskin qurib bordi.",
]

model = Topqir()
index = SearchIndex.build(model, documents)

for hit in index.search("Тошкент метроси қачон очилган?", k=2):
    print(f"{hit.score:.3f}  {hit.text}")
```

```text
0.773  Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.
0.225  Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.
```

Savol kirillda, hujjatlar lotinda. Prefiks ham, oldindan tayyorlash ham kerak emas.

## Qaysi faylni tanlash

```python
model = Topqir(backend="openvino")
```

| Backend | Hajmi | Bitta so'rov, 1 / 4 oqim | Qachon |
|---|---|---|---|
| `torch` (standart) | 270 MB | 12,8 / 5,8 ms | GPU bor yoki to'liq aniqlik kerak |
| `openvino` | **68 MB** | 4,8 / 3,8 ms | Protsessorli server |
| `onnx` | 69 MB | 3,9 / 2,7 ms | Protsessorli server, ONNX Runtime ishlatilsa |

Vaqt Intel Core Ultra 5 245KF protsessorida o'lchangan. O'z kompyuteringizda o'lchash: [`benchmarks/speed.py`](benchmarks/speed.py).

## Qo'shimcha imkoniyatlar

```python
from topqir import chunk

model = Topqir(dimensions=256)
passages = chunk(long_text, words=100, overlap=20)
index = SearchIndex.build(model, passages)
index.save("docs.npz")
```

- `dimensions=256`: indeks uchdan birga kichrayadi, o'zbekcha aniqlikning 99% ga yaqini saqlanadi.
- `chunk`: model 100 so'zgacha bo'lgan matnlarda o'qitilgan, uzun hujjatni avval bo'laklarga ajrating.
- Buyruq qatori: `topqir search passages.txt "metro qachon ochilgan" -k 3`

To'liq qo'llanma: [docs/usage.md](docs/usage.md) (inglizcha). Misollar: [examples/](examples/).

## Cheklovlar

- **Matn uzunligi.** 320 tokengacha (100 ta o'zbekcha so'zga yaqin) matnlarda o'qitilgan.
- **Ruscha** katta ko'p tilli modellarga qaraganda sust (Belebele: 75,0, bge-m3 da 90,0). Eng zaif holat: to'liq ruscha savol bilan o'zbekcha hujjatni qidirish (54,9, bge-m3 da 80,6). O'zbekcha savol ichidagi ruscha so'zlar yaxshi ishlaydi.
- **Vazifalar.** Faqat qidiruvda baholangan. Klasterlash va tasniflash o'lchanmagan.
- **Soha.** O'qitish matnlari asosan veb, yangilik va ensiklopediya. Huquq, tibbiyot kabi sohalarda natija pastroq bo'lishi mumkin.

## Litsenziya

- Bu repozitoriydagi **kod**: [MIT](LICENSE).
- **Model vaznlari**: [Topqir Evaluation License](MODEL_LICENSE).
  - Bepul: sinov, benchmark, tadqiqot, ta'lim, daromad keltirmaydigan shaxsiy loyiha va ishlab chiqarishga chiqmagan prototip.
  - Tijorat litsenziyasi kerak: modelni biznesda ishlab chiqarishda ishlatish, sotish yoki xizmat sifatida taqdim etish, shu maqsadda qayta o'qitish yoki distillash.

**Tijorat litsenziyasi:** email [rustamm.nuriddinov@gmail.com](mailto:rustamm.nuriddinov@gmail.com) yoki Telegram [@rustamcomm](https://t.me/rustamcomm).
