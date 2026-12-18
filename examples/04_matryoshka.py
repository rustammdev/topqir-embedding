from topqir import SearchIndex, Topqir

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
    "Orol dengizi XX asrning ikkinchi yarmida keskin qurib bordi.",
]
query = "metro qachon qurilgan"

for dimensions in (384, 256, 128):
    index = SearchIndex.build(Topqir(dimensions=dimensions), documents)
    best = index.search(query, k=1)[0]
    size_kb = index.vectors.nbytes / 1024
    print(f"{dimensions} dims  {size_kb:.1f} KB  {best.score:.3f}  {best.text}")
